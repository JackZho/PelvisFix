# coding = utf-8
"""
Stage II 复位精度评测 —— 以 PENGWIN 2026 Task 3 的 GT 复位矩阵为真值。

评测协议（对齐论文 Table II）：
    - 对每个"GT 中发生了位移"的碎片，比较预测变换与 GT 变换；
    - 平移误差 = ||t_pred - t_gt|| (mm)；
    - 旋转误差 = 夹角(R_pred^T R_gt) (deg)；
    - 论文方法不处理骶骨骨折，骶骨碎片被计入 unhandled 单独统计。

用法：
    python evaluate_reduction_gt.py --cases 001 002 003 --output-csv output/reduction_gt.csv
    python evaluate_reduction_gt.py --cases all --limit 30
"""
import argparse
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
    预测复位与 GT 复位各自处在任意全局坐标系下，直接比较逐碎片变换没有意义。
    先用对应顶点做一次 Kabsch 全局对齐，消除整体刚体偏差，再比较逐碎片误差。
    """
    P, Q = [], []
    for fid in fids:
        verts = sample_points(objs[fid][0])
        hom = np.hstack([verts, np.ones((verts.shape[0], 1))])
        P.append((hom @ transforms[fid].T)[:, :3])
        Q.append((hom @ gt[fid].T)[:, :3])
    return rigid_from_correspondence(np.vstack(P), np.vstack(Q))


def run_case(case_id):
    objs, gt = T.load_case(case_id)
    frag_dict = {fid: T.vtk_polydata_from_arrays(verts, faces)
                 for fid, (verts, faces) in objs.items()}

    start = time.time()
    transforms, _ = pelvis_regis_polylist(frag_dict)
    elapsed = time.time() - start

    moved = [fid for fid, m in gt.items() if not np.allclose(m, np.eye(4), atol=1e-6)]
    handled = [fid for fid in moved if fid in transforms]
    unhandled = [fid for fid in moved if fid not in transforms]

    t_errs, r_errs = [], []
    if handled:
        G = global_align(objs, gt, transforms, handled)
        for fid in handled:
            centroid = objs[fid][0].mean(axis=0)
            t_errs.append(T.translation_error_mm(
                G @ transforms[fid], gt[fid], centroid=centroid))
            r_errs.append(T.rotation_angle_deg(G[:3, :3] @ transforms[fid][:3, :3],
                                               gt[fid][:3, :3]))

    left = [f for f in objs if T.bone_of(f) == 'LI']
    right = [f for f in objs if T.bone_of(f) == 'RI']
    side = 'RI' if len(right) > len(left) else ('LI' if len(left) > len(right) else 'tie')

    return {
        'case_id': case_id,
        'status': 'ok',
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
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', default=['all'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--output-csv', default='output/reduction_gt_eval.csv')
    args = parser.parse_args()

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
            row = run_case(cid)
            print(f"{cid}: ok  moved={row['n_gt_moved']} handled={row['n_handled']} "
                  f"T={row['t_err_mean']}mm R={row['r_err_mean']}deg ({row['elapsed_sec']}s)",
                  flush=True)
        except Exception as exc:
            row = {'case_id': cid, 'status': f'error: {str(exc)[:70]}'}
            print(f'{cid}: {row["status"]}', flush=True)
        rows.append(row)

    ok = [r for r in rows if r['status'] == 'ok']
    if ok:
        t_all = [r['t_err_mean'] for r in ok]
        r_all = [r['r_err_mean'] for r in ok]
        print(f"\n=== Stage II GT evaluation ===\n"
              f"cases: {len(rows)}, ok: {len(ok)}\n"
              f"translation error: {np.mean(t_all):.2f} ± {np.std(t_all):.2f} mm\n"
              f"rotation error:    {np.mean(r_all):.2f} ± {np.std(r_all):.2f} deg\n"
              f"unhandled fragments: {sum(r['n_unhandled'] for r in ok)}")

    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
    import csv
    fields = ['case_id', 'status', 'n_frags', 'fractured_side', 'n_gt_moved',
              'n_handled', 'n_unhandled', 'unhandled_ids',
              't_err_mean', 't_err_max', 'r_err_mean', 'r_err_max', 'elapsed_sec']
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in fields})
    print(f'Results saved to: {args.output_csv}')


if __name__ == '__main__':
    main()
