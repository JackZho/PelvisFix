# coding = utf-8
"""诊断 P2 'SetTransform' 错误的来源"""
import os, sys, traceback
sys.path.insert(0, '.')

def test_pelvis_regis():
    print("=" * 60)
    print("Testing pelvis_regis for case 001")
    print("=" * 60)
    
    from Reduction_methods import Nii_Reconstruct_all_label, stl2ptd_onefile, stl2ptd_list
    from Reduction_methods import trans_sacrum_ptc, rigid_regis, icp_regis, trans_by_face
    from Reduction_methods import trans_polydata
    import copy
    import numpy as np
    import SimpleITK as sitk
    
    rebuild_path = 'tempt/label_paper_format.nii.gz'
    
    # Simulate what run_from_fragment_label does
    from PredictImpl import adapt_fragment_label
    label_path, right_ids, left_ids = adapt_fragment_label(
        '01_FractureCT/PENGWIN_Task1/labels/001.mha', 
        os.path.join('tempt', 'label_paper_format.nii.gz'))
    
    print(f"label_path: {label_path}")
    print(f"right_ids: {right_ids}, left_ids: {left_ids}")
    
    # Step 1: Reconstruct all labels to polydata
    print("\n[Step 1] Reconstructing polydata...")
    try:
        pelvis_polydata_list = Nii_Reconstruct_all_label(rebuild_path, 50, 0.005, 180)
        print(f"  Polydata count: {len(pelvis_polydata_list)}")
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        return
    
    # Step 2: Build right/left/sacrum lists
    print("\n[Step 2] Building fragment lists...")
    right_list = [pelvis_polydata_list[int(c)-1] for c in right_ids]
    left_list = [pelvis_polydata_list[int(c)-1] for c in left_ids]
    sacrum_list = [pelvis_polydata_list[0]]
    print(f"  Right list len: {len(right_list)}, Left list len: {len(left_list)}")
    
    # Step 3: Extract point clouds
    print("\n[Step 3] Extracting point clouds...")
    try:
        if len(left_list) <= len(right_list):
            ptclist = stl2ptd_list(right_list)
            polylist = right_list
            model_ptc = stl2ptd_onefile(left_list)
            print("  Using right as fragments, left as template")
        else:
            ptclist = stl2ptd_list(left_list)
            polylist = left_list
            model_ptc = stl2ptd_onefile(right_list)
            print("  Using left as fragments, right as template")
        print(f"  Point cloud count: {len(ptclist)}")
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        return
    
    # Step 4: Symmetry estimation
    print("\n[Step 4] Computing symmetry plane...")
    try:
        sacrum_ptc = stl2ptd_onefile(sacrum_list)
        ma1, trans_ma = trans_sacrum_ptc(sacrum_ptc, sacrum_list)
        print(f"  ma1 type: {type(ma1).__name__}")
        print(f"  trans_ma type: {type(trans_ma).__name__}")
        print(f"  ma1 shape: {ma1.shape}")
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        return
    
    # Step 5: Transform model
    print("\n[Step 5] Transforming model...")
    try:
        model_sym = copy.deepcopy(model_ptc)
        model_sym.transform(ma1)
        model_sym.transform(trans_ma)
        print(f"  Model transformed successfully")
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        return
    
    # Step 6: Rigid registration (this is where it might fail)
    print("\n[Step 6] Rigid registration loop...")
    ptc_after_list = []
    tra_matrix = []
    for k in range(0, len(polylist)):
        print(f"  Processing fragment {k+1}/{len(polylist)}...")
        try:
            trans = rigid_regis(ptclist[k], model_sym, ptc_after_list)
            print(f"    rigid_regis OK")
            
            print(f"  Applying trans_polydata to fragment {k}...")
            trans_polydata(polylist[k], trans)
            print(f"    trans_polydata OK")
            
            tra = np.asarray(trans)
            tra_matrix.append(tra)
        except Exception as e:
            print(f"  FAILED at k={k}: {e}")
            traceback.print_exc()
            return
    
    print("\n" + "=" * 60)
    print("SUCCESS - All steps completed!")
    print("=" * 60)

if __name__ == '__main__':
    test_pelvis_regis()
