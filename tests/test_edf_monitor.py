import unittest
from types import SimpleNamespace
import networkx as nx
from src.baselines.edf_monitor import edf_deadline

class DeadlineTests(unittest.TestCase):
    def test_constraint_uses_predecessor_end_not_current_time(self):
        graph = nx.DiGraph()
        graph.add_edge('on', 'off', info={'IsCritical': True, 'Interval': 100})
        state = SimpleNamespace(constraints=graph, current_time=80,
            completed_entries=[SimpleNamespace(subtask=SimpleNamespace(name='on'), schedule_end_time=12)])
        self.assertEqual(edf_deadline(SimpleNamespace(name='off'), state, 9, 20), 112)

    def test_multiple_release_constraints_take_latest(self):
        graph = nx.DiGraph()
        graph.add_edge('a', 'target', info={'IsCritical': False, 'Interval': 10})
        graph.add_edge('b', 'target', info={'IsCritical': False, 'Interval': 5})
        state = SimpleNamespace(constraints=graph, current_time=20,
            completed_entries=[SimpleNamespace(subtask=SimpleNamespace(name=n), schedule_end_time=t)
                               for n, t in [('a', 2), ('b', 30)]])
        self.assertEqual(edf_deadline(SimpleNamespace(name='target'), state, 0, 1), 35)

if __name__ == '__main__':
    unittest.main()
