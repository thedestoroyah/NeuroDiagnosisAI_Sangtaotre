"""Kiểm hợp đồng số liệu MRI và bảo đảm notebook không chạy mô hình tiên lượng."""
import ast
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import nbformat

from evaluation_core import summarize_mri, read_reference_mask
from mri_plan_reporting import duplicates_contract, mri_contract, segmentation_contract, export_mri_plan

ROOT=Path(__file__).resolve().parent


def row(cid,label='glioma',detected=True,roi_ok=True):
    tumor=label!='normal'
    r={'case_id':cid,'source_filename':cid+'.jpg','gt_label':label,'is_tumor':tumor,
       'detected':detected,'roi_ok':roi_ok and tumor and detected,'bbox_iou':.8 if roi_ok else .2,
       'detection_status':'ok','segmentation_status':'ok' if detected else 'not_run',
       'classification_status':'ok' if detected else 'not_run','cls_raw':label if detected else None,
       'cls_gt_margin_app':label if tumor else None,'cls_gt_roi15':label if tumor else None,
       'cls_margin15':label if detected else None,'det_conf':.9 if detected else None,
       'normal_referred_for_confirmation':not tumor and not detected,
       'e2e_tumor_correct':tumor and detected and roi_ok,
       'seg_dice_full':.8 if detected and tumor else 0. if tumor else None,
       'seg_iou_full':.6 if detected and tumor else 0. if tumor else None,
       'seg_dice_conditional_roi':.8 if detected and tumor else None,
       'seg_iou_conditional_roi':.6 if detected and tumor else None,'errors':{}}
    for m in ('odam','seg_eigen_cam','finer_cam'):
        r.update({m+'_status':'ok' if detected else 'not_run',m+'_hit':bool(tumor) if detected else None,m+'_energy':.7 if detected else None})
    return r


class MRIReviewTests(unittest.TestCase):
    def test_reference_mask_stays_2d_when_ultralytics_patches_cv2(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mask.png'
            expected=np.zeros((8,9),dtype=np.uint8)
            expected[2:5,3:7]=255
            Image.fromarray(expected).save(path)
            with patch('cv2.imread',return_value=expected[:,:,None]):
                actual=read_reference_mask(path)
            self.assertEqual(actual.shape,(8,9))
            np.testing.assert_array_equal(actual,expected)

    def setUp(self):
        self.rows=[row('a'),row('b',detected=False),row('c','pituitary',roi_ok=False),row('n1','normal',detected=False),row('n2','normal')]
        self.audit={'status':'DONE_FOR_SUPPLIED_DIRS','training_dirs_scanned':[{'directory':'det'},{'directory':'seg'}],
                    'matched_case_ids_by_source':{'det_train':['b'],'seg_train':['c']},'flagged_case_ids':['b','c']}
        self.duplicates=duplicates_contract(self.audit,5)

    def test_stage_denominators_and_end_to_end(self):
        result=mri_contract(self.rows,self.duplicates,{'device':'cpu'})
        stages={r['stage']:r for r in result['stages']}
        self.assertEqual((stages['detection_miss']['n_error'],stages['detection_miss']['n_in']),(1,3))
        self.assertEqual(stages['roi_mislocated']['n_in'],2)
        self.assertEqual(result['end_to_end']['n_correct'],1)
        self.assertEqual(result['end_to_end']['n_correct_any_roi'],2)
        self.assertEqual(result['end_to_end']['n_normal_to_review'],1)
        self.assertEqual(result['clean_subset']['n_tumor'],1)

    def test_xai_population_matches_plan(self):
        xai={r['method']:r for r in mri_contract(self.rows,self.duplicates,{})['xai_vs_annotation']}
        self.assertEqual(xai['odam']['n'],3)  # gồm Normal báo nhầm
        self.assertEqual(xai['finer_cam']['n'],1)  # chỉ ROI đúng

    def test_four_duplicate_pairs(self):
        self.assertEqual([(p['query'],p['against']) for p in self.duplicates['pairs']],
                         [('det_test','det_train'),('det_test','seg_train'),('seg_test','seg_train'),('seg_test','det_train')])
        self.assertEqual(self.duplicates['flagged']['det_test'],['b','c'])
        self.assertEqual(self.duplicates['flagged']['seg_test'],['c'])

    def test_segmentation_clean_and_all_tumor(self):
        result=segmentation_contract(self.rows,self.duplicates)
        self.assertEqual(result['n_detected'],2)
        self.assertEqual(result['n_leaked'],1)
        self.assertAlmostEqual(result['dice_mean_clean'],.8)
        self.assertAlmostEqual(result['full_image_all_tumor']['dice_mean_including_misses_as_zero'],1.6/3)

    def test_notebook_has_no_prognosis_execution(self):
        nb=nbformat.read(ROOT/'NeuroDiagnosisAI_BRISC424_MRI_Evaluation.ipynb',as_version=4)
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type=='code':
                ast.parse(c.source)
                for text in ('import prognosis_evaluation','run_oof(', 'RUN_PROGNOSIS','TumorAnalysisPipeline('):
                    self.assertNotIn(text,c.source)

    def test_export_report_files_and_no_fake_full_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            result=export_mri_plan(output,self.rows,self.audit,summarize_mri(self.rows,['b','c']),
                                   {'status':'NOT_REVIEWED','n_verified_expert_ratings':0},{'models_loaded':['YOLOv11','DynUNet','DenseNet169']},
                                   {'classification':{'accuracy':318/326},'segmentation':{'dice':.9276617851472388}},
                                   {'device':'cpu','run_xai':True})
            for name in ('mri_e2e_summary.json','mri_e2e_rows.csv','segmentation_eval.json','duplicates.json','metric_reconciliation.json','report_mri.html','requirements_evidence.csv'):
                self.assertTrue((output/name).is_file(),name)
            self.assertFalse(result['completion']['mri_numeric_report_ready'])
            self.assertIsNone(result['prognosis_ablation'])
            self.assertEqual(result['mri_e2e']['dataset']['n_images'],3)
            self.assertEqual(result['mri_e2e']['reporting_population']['n_processed'],5)
            all_results=json.loads((output/'mri_e2e_summary_all424.json').read_text(encoding='utf-8'))
            self.assertEqual(all_results['dataset']['n_images'],5)


if __name__=='__main__': unittest.main(verbosity=2)
