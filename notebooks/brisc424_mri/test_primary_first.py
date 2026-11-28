"""Chạy ưu tiên ca không cờ và xuất kết quả từ checkpoint dở dang (không cần mô hình hay dữ liệu thật)."""
import json
import tempfile
import unittest
from pathlib import Path

from evaluation_core import order_cases, summarize_mri
from mri_plan_reporting import export_mri_plan
from primary_first import primary_ids, read_checkpoint_rows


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


AUDIT = {'status': 'DONE_FOR_SUPPLIED_DIRS', 'training_dirs_scanned': [{'directory': 'det'}, {'directory': 'seg'}],
         'matched_case_ids_by_source': {'det_train': ['b'], 'seg_train': ['c']}, 'flagged_case_ids': ['b', 'c']}


class PrimaryFirstTests(unittest.TestCase):
    def test_primary_ids_exclude_flagged_cases(self):
        self.assertEqual(primary_ids(AUDIT, ['a', 'b', 'c', 'n1', 'n2']), {'a', 'n1', 'n2'})

    def test_order_cases_puts_primary_first_and_is_stable(self):
        cases = [{'case_id': x} for x in ['a', 'b', 'c', 'n1', 'n2']]
        ordered = [c['case_id'] for c in order_cases(cases, {'a', 'n1', 'n2'})]
        self.assertEqual(ordered, ['a', 'n1', 'n2', 'b', 'c'])
        self.assertEqual([c['case_id'] for c in order_cases(cases, None)], ['a', 'b', 'c', 'n1', 'n2'])

    def test_read_checkpoint_rows_ignores_truncated_last_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'mri_rows.jsonl').write_text(json.dumps(row('a')) + '\n' + json.dumps(row('b')) + '\n{"case_id": "c", "gt_la', encoding='utf-8')
            self.assertEqual([r['case_id'] for r in read_checkpoint_rows(Path(tmp))], ['a', 'b'])

    def test_export_partial_run_keeps_audit_total_in_duplicates(self):
        rows = [row('a'), row('n1', 'normal', detected=False), row('n2', 'normal')]  # chỉ 3 ca không cờ đã chạy
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            export_mri_plan(output, rows, AUDIT, summarize_mri(rows), {'status': 'NOT_REVIEWED', 'n_verified_expert_ratings': 0},
                            {'models_loaded': []}, {'classification': {'accuracy': .97}, 'segmentation': {'dice': .9}},
                            {'device': 'cpu', 'run_xai': True}, n_images_total=5)
            duplicates = json.loads((output / 'duplicates.json').read_text(encoding='utf-8'))
            summary = json.loads((output / 'mri_e2e_summary.json').read_text(encoding='utf-8'))
        self.assertEqual({p['n_query'] for p in duplicates['pairs']}, {5})
        self.assertEqual(summary['dataset']['n_images'], 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
