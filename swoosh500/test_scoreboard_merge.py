import unittest
from .scoreboard_merge import merge,FIELDS
class MergeTest(unittest.TestCase):
 def test_conflict(self):
  p={'rows':[{'t':1,'fields':dict.fromkeys(FIELDS,'0')}]};c={'rows':[{'t':1,'fields':{'points_top':[{'text':'15','confidence':95}]}}]};r=merge(p,c)[0];self.assertIsNone(r['fields']['points_top']);self.assertEqual(r['status']['points_top'],'conflict');self.assertEqual(r['fields']['games_top'],'0')
 def test_missing(self):
  p={'rows':[{'t':1,'fields':dict.fromkeys(FIELDS)}]};r=merge(p,{'rows':[]})[0];self.assertTrue(all(v is None for v in r['fields'].values()))
