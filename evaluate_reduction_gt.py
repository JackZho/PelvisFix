# coding = utf-8
"""
Stage II 复位精度评测 —— 以 PENGWIN 2026 Task 3 的 GT 复位矩阵为真值。

评测协议（对齐论文 Table II）：
    - 对每个"GT 中发生了位移"的碎片，比较预测变换与 GT 变换；
    - 平移误差 = ||t_pred - t_gt|| (mm)；
    - 旋转误差 = 夹角(R_pred^T R_gt) (deg)；
    - 论文方法不处理骶骨骨折，骶骨碎片被计入 unhandled 单独统计。

坐标系约定（重要）：
    Stage II 只移动患侧碎片，健侧与骶骨保持原位，因此预测复位与 GT 复位
    处在同一个 OBJ 坐标系里，不存在需要额外估计的全局对齐。平移误差必须
    按"碎片质心在变换后的位移差"计算，不能直接相减平移分量 t —— 骨盆网格
    原点可能距碎片上千毫米，1° 的旋转就能在 t 上放大出几十毫米的假误差。
    旧版本用 Kabsch 估计全局对齐，会把碎片错误吸收成整体刚体偏差，掩盖
    真实错误，因此默认关闭（--gauge estimate 仅供对照）。

用法：
    python evaluate_reduction_gt.py --cases 001 002 003 --output-csv output/reduction_gt.csv
    python evaluate_reduction_gt.py --cases all --limit 30
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import task3_data as T
from Reduction_methods import pelvis_regis_polylist


def rigid_from_correspondence(P, Q):
    """Kabsch：求使 P 对齐到 Q 的刚体变换 4x4（无缩放）"""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = qc - R @ pc
    return T


def sample_points(verts, max_pts=2000):
    step = max(1, int(np.ceil(verts.shape[0] / max_pts)))
    return verts[::step]


def global_align(objs, gt, transforms, fids):
    """
    【仅供对照，非默认口径】用对应顶点做一次 Kabsch 全局对齐。

    预测与 GT 本来就在同一坐标系下，估计全局对齐会把逐碎片的错误
    吸收成整体刚体偏差，使指标偏乐观。
    """
    P, Q = [], []
    for fid in fids:
        verts = sample_points(objs[fid][0])
        hom = np.hstack([verts, np.ones((verts.shape[0], 1))])
        P.append((hom @ transforms[fid].T)[:, :3])
        Q.append((hom @ gt[fid].T)[:, :3])
    return rigid_from_correspondence(np.vstack(P), np.vstack(Q))


def is_eligible(objs, gt):
    """
    论文镜像法的适用病例：骶骨完整、仅单侧髂骨骨折、健侧无位移。
    """
    sacrum = [f for f in objs if T.bone_of(f) == 'SA']
    left = [f for f in objs if T.bone_of(f) == 'LI']
    right = [f for f in objs if T.bone_of(f) == 'RI']
    if not sacrum or not left or not right:
        return False
    if any(not np.allclose(gt[f], np.eye(4), atol=1e-6) for f in sacrum):
        return False

    def side_state(fids):
        moved = any(not np.allclose(gt[f], np.eye(4), atol=1e-6) for f in fids)
        return len(fids), moved

    ln, l_moved = side_state(left)
    rn, r_moved = side_state(right)
    # 一侧完整单块且未位移，另一侧有碎片位移
    return ((ln == 1 and not l_moved and r_moved) or
            (rn == 1 and not r_moved and l_moved))


def run_case(case_id, template_mode='mirror', face_refine=True, ssm=None,
             ssm_pc=10, gauge='none', anchor='reference'):
    objs, gt = T.load_case(case_id)
    if template_mode != 'mirror' and ssm is None:
        raise ValueError(f"template_mode='{template_mode}' 需要 SSM 模型")
    frag_dict = {fid: T.vtk_polydata_from_arrays(verts, faces)
                 for fid, (verts, faces) in objs.items()}

    start = time.time()
    transforms, _ = pelvis_regis_polylist(
        frag_dict, template_mode=template_mode, face_refine=face_refine,
        ssm=ssm, ssm_pc=ssm_pc, anchor=anchor)
    elapsed = time.time() - start

    moved = [fid for fid, m in gt.items() if not np.allclose(m, np.eye(4), atol=1e-6)]
    handled = [fid for fid in moved if fid in transforms]
    unhandled = [fid for fid in moved if fid not in transforms]

    t_errs, r_errs, per_frag = [], [], []
    if handled:
        G = np.eye(4)
        if gauge == 'estimate':
            G = global_align(objs, gt, transforms, handled)
        for fid in handled:
            centroid = objs[fid][0].mean(axis=0)
            t_err = T.translation_error_mm(G @ transforms[fid], gt[fid],
                                           centroid=centroid)
            r_err = T.rotation_angle_deg(G[:3, :3] @ transforms[fid][:3, :3],
                                         gt[fid][:3, :3])
            t_errs.append(t_err)
            r_errs.append(r_err)
            per_frag.append({'case_id': case_id, 'fragment_id': fid,
                             'n_vertices': int(objs[fid][0].shape[0]),
                             't_err_mm': round(float(t_err), 3),
                             'r_err_deg': round(float(r_err), 3)})

    left = [f for f in objs if T.bone_of(f) == 'LI']
    right = [f for f in objs if T.bone_of(f) == 'RI']
    side = 'RI' if len(right) > len(left) else ('LI' if len(left) > len(right) else 'tie')

    return {
        'case_id': case_id,
        'status': 'ok',
        'template': f'{template_mode}{"+face" if face_refine else ""}',
        'eligible': int(is_eligible(objs, gt)),
        'n_frags': len(objs),
        'fractured_side': side,
        'n_gt_moved': len(moved),
        'n_handled': len(handled),
        'n_unhandled': len(unhandled),
        'unhandled_ids': ' '.join(str(i) for i in sorted(unhandled)),
        't_err_mean': round(float(np.mean(t_errs)), 2) if t_errs else 0.0,
        't_err_max': round(float(np.max(t_errs)), 2) if t_errs else 0.0,
        'r_err_mean': round(float(np.mean(r_errs)), 2) if r_errs else 0.0,
        'r_err_max': round(float(np.max(r_errs)), 2) if r_errs else 0.0,
        'elapsed_sec': round(elapsed, 1),
        '_per_frag': per_frag,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', default=['all'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--template', choices=['mirror', 'ssm', 'hybrid', 'ssm_main'],
                        default='mirror',
                        help='健侧模板构造方式（消融）；ssm_main 用于双侧骨折')
    parser.add_argument('--anchor', choices=['reference', 'none'], default='none',
                        help='输出锚定：none=保留与模板对齐后的绝对位姿（默认，'
                             '实测优于锚定），reference=最大骨块保持原位')
    parser.add_argument('--no-face-refine', action='store_true',
                        help='关闭断面精配准')
    parser.add_argument('--ssm-path', default='output/ssm_hemi/pelvic_hemi_ssm.npz')
    parser.add_argument('--ssm-pc', type=int, default=10)
    parser.add_argument('--eligible-only', action='store_true',
                        help='只评测论文镜像法适用病例（骶骨完整+单侧髂骨骨折）')
    parser.add_argument('--gauge', choices=['none', 'estimate'], default='none',
                        help='全局对齐口径：none=直接用同一坐标系（默认），'
                             'estimate=Kabsch 估计（偏乐观，仅对照）')
    parser.add_argument('--voxel', type=float, default=0.0,
                        help='覆盖粗配准下采样体素（mm），0 表示用模块默认值')
    parser.add_argument('--icp', choices=['point2point', 'point2plane'],
                        default='point2point', help='精配准估计器')
    parser.add_argument('--eps-d', type=float, default=0.0,
                        help='覆盖断面匹配 eps_d（mm），0 表示用模块默认值')
    parser.add_argument('--eps-r', type=float, default=0.0,
                        help='覆盖断面匹配 eps_r（mm），0 表示用模块默认值')
    parser.add_argument('--no-full-plane', action='store_true',
                        help='对称面只更新 x 偏移（论文原始做法）')
    parser.add_argument('--output-csv', default='output/reduction_gt_eval.csv')
    parser.add_argument('--per-frag-csv', default='',
                        help='可选：输出逐碎片误差明细')
    args = parser.parse_args()

    face_refine = not args.no_face_refine

    import Reduction_methods as RM
    if args.voxel > 0:
        RM.PTC_VOXEL = args.voxel
    RM.ICP_ESTIMATOR = args.icp
    if args.eps_d > 0:
        RM.EPS_D = args.eps_d
    if args.eps_r > 0:
        RM.EPS_R = args.eps_r
    RM.FULL_PLANE = not args.no_full_plane

    ssm = None
    if args.template != 'mirror':
        from ssm_hemi import HemiSSM
        ssm = HemiSSM(args.ssm_path)

    all_ids = T.case_ids()
    if args.cases == ['all']:
        case_list = all_ids
    else:
        case_list = [c for c in args.cases if c]
    if args.limit:
        case_list = case_list[:args.limit]

    rows = []
    for cid in case_list:
        try:
            row = run_case(cid, template_mode=args.template,
                           face_refine=face_refine, ssm=ssm, ssm_pc=args.ssm_pc,
                           gauge=args.gauge, anchor=args.anchor)
            if args.eligible_only and not row['eligible']:
                continue
            print(f"{cid}: ok  moved={row['n_gt_moved']} handled={row['n_handled']} "
                  f"T={row['t_err_mean']}mm R={row['r_err_mean']}deg ({row['elapsed_sec']}s)",
                  flush=True)
        except Exception as exc:
            row = {'case_id': cid, 'status': f'error: {str(exc)[:70]}'}
            print(f'{cid}: {row["status"]}', flush=True)
        rows.append(row)

    ok = [r for r in rows if r['status'] == 'ok']
    tag = f'{args.template}{"+face" if face_refine else ""}'
    if ok:
        t_all = [r['t_err_mean'] for r in ok]
        r_all = [r['r_err_mean'] for r in ok]
        frags = [p for r in ok for p in r.get('_per_frag', [])]
        print(f"\n=== Stage II GT evaluation [{tag}] gauge={args.gauge} ===\n"
              f"cases: {len(rows)}, ok: {len(ok)}\n"
              f"translation error: {np.mean(t_all):.2f} ± {np.std(t_all):.2f} mm\n"
              f"rotation error:    {np.mean(r_all):.2f} ± {np.std(r_all):.2f} deg\n"
              f"unhandled fragments: {sum(r['n_unhandled'] for r in ok)}")

        # 中位数对离群病例更稳健
        print(f"translation median: {np.median(t_all):.2f} mm, "
              f"rotation median: {np.median(r_all):.2f} deg")

        if frags:
            ft = np.array([p['t_err_mm'] for p in frags])
            fr = np.array([p['r_err_deg'] for p in frags])
            print(f"per-fragment ({len(frags)}): T {ft.mean():.2f} ± {ft.std():.2f} mm "
                  f"(median {np.median(ft):.2f}), R {fr.mean():.2f} ± {fr.std():.2f} deg "
                  f"(median {np.median(fr):.2f})")
            for thresh in (10.0, 30.0):
                n = int((fr > thresh).sum())
                print(f"  fragments with rotation error > {thresh:.0f} deg: {n}")

    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
    fields = ['case_id', 'status', 'template', 'eligible', 'n_frags',
              'fractured_side', 'n_gt_moved', 'n_handled', 'n_unhandled',
              'unhandled_ids', 't_err_mean', 't_err_max', 'r_err_mean',
              'r_err_max', 'elapsed_sec']
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in fields})
    print(f'Results saved to: {args.output_csv}')

    if args.per_frag_csv:
        rows_pf = [p for r in rows for p in r.get('_per_frag', [])]
        os.makedirs(os.path.dirname(args.per_frag_csv) or '.', exist_ok=True)
        with open(args.per_frag_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['case_id', 'fragment_id',
                                                   'n_vertices', 't_err_mm',
                                                   'r_err_deg'])
            writer.writeheader()
            writer.writerows(rows_pf)
        print(f'Per-fragment results saved to: {args.per_frag_csv}')


if __name__ == '__main__':
    main()
