# coding = utf-8
"""
Stage I 五折交叉验证编排脚本。

背景：Task1 的 100 例此前全部用于单次训练，只有 fold 0 的 20 例验证集是独立口径。
本脚本把剩 4 折依次训完（fold 0 已有权重，直接复用），每折只在自己那 20 例
验证集上推理 + 评测，最终得到 100 例全部"留出"的预测，汇总成 5 折交叉验证结果。

每 30 秒把进度写进 output/stage1_5fold_progress.md，可随时打开查看，也可 tail 本进程输出。

用法：
    conda run -n PelvisFix python -u run_stage1_5fold.py
"""
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = 'Dataset501_PENGWIN_Task1_Frag'
RESULTS = f'D:/nnUNet_results/{DATASET}/nnUNetTrainerStage1Quick__nnUNetPlans__2d'
PREPROC = f'D:/nnUNet_preprocessed/{DATASET}'
RAW = f'D:/nnUNet_raw/{DATASET}'
OUT = os.path.join(ROOT, 'output')
WORK = r'D:\TMP\stage1_5fold'
PROGRESS = os.path.join(OUT, 'stage1_5fold_progress.md')
SUMMARY = os.path.join(OUT, 'stage1_5fold_summary.csv')
TRAINER = 'nnUNetTrainerStage1Quick'
EPOCHS = 80
# nnUNetv2_predict 的模块入口只有 demo 代码，必须走 conda 环境里的同名可执行文件
PREDICT_EXE = os.path.join(os.path.dirname(sys.executable), 'nnUNetv2_predict.exe')
if not os.path.exists(PREDICT_EXE):
    PREDICT_EXE = 'nnUNetv2_predict'
# fold 0 已训练完成（2026-10-25 16:29），其权重与验证结果直接复用
DONE_FOLDS = {0}

ENV = os.environ.copy()
ENV.update({
    'nnUNet_raw': 'D:/nnUNet_raw',
    'nnUNet_preprocessed': 'D:/nnUNet_preprocessed',
    'nnUNet_results': 'D:/nnUNet_results',
    'nnUNet_extTrainer': os.path.join(ROOT, 'stage1_ext_trainer'),
})

os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
splits = json.load(open(os.path.join(PREPROC, 'splits_final.json'), encoding='utf-8')) \
    if os.path.exists(os.path.join(PREPROC, 'splits_final.json')) else None


def fold_ids():
    """返回 {fold: (train_ids, val_ids)}"""
    path = os.path.join(PREPROC, 'splits_final.json')
    data = json.load(open(path, encoding='utf-8'))
    return {i: (sorted(d['train']), sorted(d['val'])) for i, d in enumerate(data)}


def run(cmd, log_path):
    with open(log_path, 'a', encoding='utf-8', errors='ignore') as f:
        f.write(f'\n[{time.strftime("%H:%M:%S")}] $ {" ".join(cmd)}\n')
        f.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        return p


def latest_epoch(fold):
    logs = sorted(glob.glob(os.path.join(RESULTS, f'fold_{fold}', 'training_log_*.txt')))
    if not logs:
        return None, None
    text = open(logs[-1], encoding='utf-8', errors='ignore').read()
    epochs = re.findall(r'Epoch (\d+)\n', text)
    times = re.findall(r'Epoch time: ([\d.]+) s', text)
    last = int(epochs[-1]) if epochs else 0
    avg = (sum(float(t) for t in times[-10:]) / max(len(times[-10:]), 1)) if times else None
    return last, avg


def write_progress(state):
    lines = ['# Stage I 五折交叉验证进度', '',
             f'> 更新于 {time.strftime("%Y-%m-%d %H:%M:%S")}', '']
    lines += ['## 总体', '',
              '| 折 | 状态 | 轮 | 平均轮耗时 | 独立 Dice(原始/后处理) |',
              '|---|---|---:|---:|---|']
    for k in sorted(state['folds']):
        s = state['folds'][k]
        eta = s.get('dice_raw', '-')
        eta2 = s.get('dice_post', '-')
        lines.append(f"| {k} | {s['status']} | {s.get('epoch', 0)}/{EPOCHS} "
                     f"| {s.get('epoch_time', '-')} | {eta} / {eta2} |")
    lines += ['', '## 当前动作', '', state['action'], '']
    if state.get('pooled'):
        lines += ['## 汇总（全部留出预测）', '', state['pooled'], '']
    lines += ['## 复现', '',
              '```powershell',
              'conda run -n PelvisFix python -u run_stage1_5fold.py',
              '```', '',
              '实时查看本文件即可；训练日志在 `D:/nnUNet_results/.../fold_<k>/training_log_*.txt`。']
    with open(PROGRESS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def predict_fold(fold, val_ids, tag='raw'):
    """在该折验证集上推理；返回输出目录"""
    if fold == 0 and tag == 'raw':
        return os.path.join(OUT, 'stage1_nnunet'), True
    in_dir = os.path.join(WORK, f'images_fold{fold}')
    out_dir = os.path.join(OUT, f'stage1_nnunet_fold{fold}')
    os.makedirs(in_dir, exist_ok=True)
    if not os.path.exists(out_dir) or len(glob.glob(os.path.join(out_dir, '*.nii.gz'))) < len(val_ids):
        for cid in val_ids:
            dst = os.path.join(in_dir, f'{cid}_0000.nii.gz')
            if not os.path.exists(dst):
                shutil.copy(os.path.join(RAW, 'imagesTr', f'{cid}_0000.nii.gz'), dst)
        cmd = [PREDICT_EXE,
               '-i', in_dir, '-o', out_dir, '-d', '501', '-c', '2d', '-f', str(fold),
               '-tr', TRAINER, '-chk', 'checkpoint_best.safetensors',
               '-npp', '1', '-nps', '1']
        p = run(cmd, os.path.join(WORK, f'fold{fold}_predict.log'))
        p.wait()
    return out_dir, True


def evaluate(pred_dir, val_ids, csv_path):
    cmd = [sys.executable, 'evaluate_stage1.py', '--pred-dir', pred_dir,
           '--cases', *val_ids, '--output-csv', csv_path]
    subprocess.run(cmd, cwd=ROOT, env=ENV,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = list(csv.DictReader(open(csv_path, encoding='utf-8')))
    if not rows:
        return None
    n = len(rows)

    def m(k):
        return sum(float(r[k]) for r in rows) / n

    return {'n': n, 'dice': m('dice_mean'), 'merged': m('merged_pairs'),
            'small_recall': m('small_recall'),
            'count_err': sum(abs(float(r['n_pred']) - float(r['n_gt'])) for r in rows) / n}


def append_summary(fold, kind, res):
    header = ['fold', 'variant', 'n', 'dice', 'count_err', 'merged_pairs', 'small_recall']
    new = not os.path.exists(SUMMARY)
    with open(SUMMARY, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        if res:
            w.writerow([fold, kind, res['n'], f"{res['dice']:.4f}",
                        f"{res['count_err']:.3f}", f"{res['merged']:.3f}",
                        f"{res['small_recall']:.3f}"])


def pool_all():
    """把 5 折各自的验证集 CSV 汇总成 100 例（每例只被自己那折的模型预测）"""
    rows, post_rows = [], []
    for fold in range(5):
        raw_csv = os.path.join(OUT, f'stage1_eval_nnunet_fold{fold}val.csv')
        post_csv = os.path.join(OUT, f'stage1_eval_nnunet_post_fold{fold}val.csv')
        if os.path.exists(raw_csv):
            rows += list(csv.DictReader(open(raw_csv, encoding='utf-8')))
        if os.path.exists(post_csv):
            post_rows += list(csv.DictReader(open(post_csv, encoding='utf-8')))
    if not rows:
        return None
    out = [f'留出预测 {len(rows)} 例（每例只由未见过它的那一折模型预测）', '',
           '| 变体 | n | 碎片 Dice | 碎片数误差 | 多块吞并 | 小碎片召回 |',
           '|---|---:|---:|---:|---:|---:|']
    for name, rs in (('nnU-Net 2d 原始', rows), ('nnU-Net 2d + 几何后处理', post_rows)):
        if not rs:
            continue
        n = len(rs)

        def m(k):
            return sum(float(r[k]) for r in rs) / n

        ce = sum(abs(float(r['n_pred']) - float(r['n_gt'])) for r in rs) / n
        out.append(f'| {name} | {n} | {m("dice_mean"):.3f} | {ce:.2f} '
                   f'| {m("merged_pairs"):.2f} | {m("small_recall"):.3f} |')
    return '\n'.join(out)


def fold_checkpoint_done(fold):
    """训练是否真的完成：nnU-Net 2.5 的 checkpoint 后缀是 .safetensors，不是 .pth"""
    return bool(glob.glob(os.path.join(RESULTS, f'fold_{fold}', 'checkpoint_final*')))


def already_in_summary(fold):
    if not os.path.exists(SUMMARY):
        return False
    with open(SUMMARY, newline='', encoding='utf-8') as f:
        return any(r['fold'] == str(fold) for r in csv.DictReader(f))


def main():
    folds = fold_ids()
    state = {'folds': {k: {'status': 'pending', 'epoch': 0} for k in range(5)},
             'action': '初始化'}
    state['folds'][0]['status'] = '已完成（复用早前权重）'

    # fold 0 已有结果：补登汇总表（只登一次）
    if (not already_in_summary(0)
            and os.path.exists(os.path.join(OUT, 'stage1_eval_nnunet_fold0val.csv'))):
        append_summary(0, 'raw', evaluate(os.path.join(OUT, 'stage1_nnunet'),
                                          folds[0][1], os.path.join(OUT, 'stage1_eval_nnunet_fold0val.csv')))
        append_summary(0, 'post', evaluate(os.path.join(OUT, 'stage1_nnunet_post'),
                                           folds[0][1], os.path.join(OUT, 'stage1_eval_nnunet_post_fold0val.csv')))
    state['folds'][0]['dice_raw'] = 0.585
    state['folds'][0]['dice_post'] = 0.582

    for fold in range(5):
        if fold in DONE_FOLDS:
            continue
        if already_in_summary(fold):
            rows = {r['variant']: r for r in csv.DictReader(open(SUMMARY, encoding='utf-8'))
                    if r['fold'] == str(fold)}
            state['folds'][fold]['status'] = '已完成'
            state['folds'][fold]['epoch'] = EPOCHS
            state['folds'][fold]['dice_raw'] = float(rows['raw']['dice'])
            state['folds'][fold]['dice_post'] = float(rows['post']['dice'])
            write_progress(state)
            continue
        val_ids = folds[fold][1]
        if not fold_checkpoint_done(fold):
            state['folds'][fold]['status'] = '训练中'
            state['action'] = f'fold {fold}：nnU-Net 2d 训练（{EPOCHS} epoch）'
            write_progress(state)
            p = run([sys.executable, '-m', 'nnunetv2.run.run_training',
                     '501', '2d', str(fold), '-tr', TRAINER],
                    os.path.join(WORK, f'fold{fold}_train.log'))
            last_logged = -1
            while p.poll() is None:
                ep, avg = latest_epoch(fold)
                if ep is not None and ep != last_logged:
                    last_logged = ep
                    state['folds'][fold]['epoch'] = ep
                    state['folds'][fold]['epoch_time'] = f'{avg:.0f}s' if avg else '-'
                    write_progress(state)
                time.sleep(30)
            if not fold_checkpoint_done(fold):
                state['folds'][fold]['status'] = '训练失败（无 checkpoint_final）'
                write_progress(state)
                return
        else:
            ep, avg = latest_epoch(fold)
            state['folds'][fold]['epoch'] = ep or EPOCHS
            state['folds'][fold]['epoch_time'] = f'{avg:.0f}s' if avg else '-'
        state['folds'][fold]['status'] = '推理中'
        state['folds'][fold]['epoch'] = EPOCHS
        state['action'] = f'fold {fold}：在 {len(val_ids)} 例验证集上推理'
        write_progress(state)
        raw_dir, _ = predict_fold(fold, val_ids)

        state['action'] = f'fold {fold}：后处理 + 评测'
        write_progress(state)
        post_dir = os.path.join(OUT, f'stage1_nnunet_post_fold{fold}')
        subprocess.run([sys.executable, 'postprocess_stage1.py', '--pred-dir', raw_dir,
                        '--out-dir', post_dir], cwd=ROOT, env=ENV,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw_csv = os.path.join(OUT, f'stage1_eval_nnunet_fold{fold}val.csv')
        post_csv = os.path.join(OUT, f'stage1_eval_nnunet_post_fold{fold}val.csv')
        r_raw = evaluate(raw_dir, val_ids, raw_csv)
        r_post = evaluate(post_dir, val_ids, post_csv)
        append_summary(fold, 'raw', r_raw)
        append_summary(fold, 'post', r_post)
        state['folds'][fold]['status'] = '已完成'
        state['folds'][fold]['dice_raw'] = f"{r_raw['dice']:.3f}" if r_raw else '-'
        state['folds'][fold]['dice_post'] = f"{r_post['dice']:.3f}" if r_post else '-'
        write_progress(state)

    state['action'] = '全部完成，汇总中'
    state['pooled'] = pool_all()
    write_progress(state)
    print(state['pooled'])


if __name__ == '__main__':
    main()
