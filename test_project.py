import unittest
import pandas as pd
from project import prep, replay, aggregate, query, historical

def fixture(i, days, declared=None):
    return {'id':str(i),'application_start_date':'2026-01-06','issue_date':str((pd.Timestamp('2026-01-06')+pd.Timedelta(days=days)).date()),'processing_time':days if declared is None else declared,'permit_type':'TEST TYPE'}

class Contract(unittest.TestCase):
    def test_labels_and_maturity(self):
        got=prep([fixture(i,d)for i,d in enumerate([29,30,31,180,181,-1])]+[fixture(6,40,0)])
        self.assertEqual(got.label.tolist(),[0,0,1,1])
    def test_budget_and_tie_order(self):
        d=prep([fixture(0,1),fixture(1,60),fixture(2,45)])
        a=aggregate(replay(d,[.1,.9,.9],1))
        self.assertEqual((a['selected'],a['captured'],a['late']),(1,1,2))
        self.assertEqual(aggregate(replay(d,[0,0,0],1))['captured'],0)
    def test_baseline_unseen_category(self):
        d=prep([fixture(0,1),fixture(1,60)])
        u=d.copy();u['permit_type']='UNSEEN'
        self.assertEqual(historical(d,u).tolist(),[.5,.5])
    def test_query_no_address_or_description(self):
        self.assertNotIn('street',query('2026-01-01','2026-04-01'))
        self.assertIn('application_start_date',query('2026-01-01','2026-04-01'))
if __name__=='__main__':
    unittest.main()
