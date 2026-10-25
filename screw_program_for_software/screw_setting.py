# coding = utf-8
import os
import numpy as np

cwd = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/')

data_name = 'data0092'

# the directory that store pcd files
pcd_dir = cwd + '/cases/' + data_name + '/face_pointcloud'

# the directory that store stl files
stl_dir = cwd + '/cases/' + data_name + '/stl_after_regis'

# stl outputpath
save_stl = cwd + '/export_screw_stl/' + data_name

# the directory that store npy files
# mtx_dir = cwd + '/data/data0014/trans_matrix'

# # the path of label file
# label_dir = cwd + '/data/label0014.nii.gz'

# # the path of image file
# img_dir = cwd + '/data/image0014.nii.gz'

# color space
color = [0,   1,   0,
         0,   0,   1,
         1,   1,   0,
         1,   0,   1,
         0,   1,   1,
         1,   1,   1]

# the number of neighborhoods in remove outliers
nd = 20

# the statistic ratio in remove outliers
std_rt = 2

# threhold in svm
svm_threshold = 2

# threshold in get_effect_pcd
gep_threshold = 3

# threhold in separate_point
sp_threshold = 6

# radius in separate_point
sp_radius = 60

# radius of screw (s_r = 1.5 mm) — Table I
screw_radius = 1.5

# length of screw
screw_length = 30

# the ratio of line to screw in length
line_length_rate = 20

# radius in KDTree searching while refining path_info
path_refine_radius = 40

# eps in relu_refine_dir
rrd_eps_max = 0.4
rrd_eps_min = 0.3

# max distance in ransac
ransac_eps = 1

# angle eps in estimate screw length
angle_eps = 5

# distance eps in estimate screw length
dist_eps = 4

# ===== Paper Table I parameter alignment =====
# cone_angle φ = π/6 — generate candidate directions around reference axis
cone_angle = np.pi/6

# R_c = 18, R_r = 15 — resolution of cone sweep (circle x radius steps)
r_res = 18  # radius resolution: 18 steps along cone height
c_res = 15  # circle resolution: 15 rotations (24° apart)

# sliding window width χ = 8 * s_r = 12 mm — Chebyshev center search
# In core_software.py this maps to `length_eps` and internal window sizing
length_eps = int(round(8 * screw_radius))  # 12

# ===== 螺钉数量与初始方向（论文 Eq.(9)(10) 与 Table I）=====
# ε_s1 = 6, ε_s2 = 30 — 断面 PCA 投影宽 l_max 判 0/1/2 颗螺钉
eps_s1 = 6
eps_s2 = 30

# r_p = 20 — 初始方向判定所用 PCA 球半径
r_p = 20

# ε_p = 0.6 — 球内 PCA 第一主成分方差贡献阈值
eps_p = 0.6

# 同一断面植入 2 颗螺钉时的最小间距系数（× s_r），即 4 * 1.5 = 6 mm
two_screw_sep_rate = 4

# point cloud down sample
voxel_size = 1

# resolution in explore
resolution = 8
