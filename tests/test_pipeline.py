"""Check orchestration contracts without starting expensive training jobs."""
import argparse
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from sparse2geo_stage1.pipeline import add_arguments, resolve_settings, run_pipeline
from sparse2geo_stage1.workflow import initialize


def arguments(*argv):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return parser.parse_args(argv)


class PipelineTests(unittest.TestCase):
    def test_config_relative_paths_and_cli_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'pipeline.yaml'
            config.write_text(yaml.safe_dump(dict(profile='betaseg', data_root='data',
                run_root='run', geometry_python='python', batch_size=512)), encoding='utf-8')
            settings = resolve_settings(arguments('--config', str(config), '--batch-size', '16'))
            self.assertEqual(settings['data_root'], Path(tmp).resolve() / 'data')
            self.assertEqual(settings['run_root'], Path(tmp).resolve() / 'run')
            self.assertEqual(settings['batch_size'], 16)
            override = resolve_settings(arguments('--config', str(config), '--run-root', 'local-run'))
            self.assertEqual(override['run_root'], Path('local-run').resolve())

    def test_unknown_setting_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'pipeline.yaml'
            config.write_text('batch_szie: 512\n', encoding='utf-8')
            with patch('sparse2geo_stage1.pipeline.subprocess.run') as execute:
                with self.assertRaisesRegex(ValueError, 'Unknown pipeline settings'):
                    run_pipeline(arguments('--config', str(config)))
                execute.assert_not_called()

    def test_all_stages_route_to_the_correct_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            initialize('urocell', Path(tmp) / 'data', run)
            args = arguments('--profile', 'urocell', '--data-root', str(Path(tmp) / 'data'),
                '--run-root', str(run), '--train-python', 'training-python',
                '--geometry-python', 'geometry-python')
            with patch('sparse2geo_stage1.pipeline.subprocess.run') as execute, contextlib.redirect_stdout(io.StringIO()):
                run_pipeline(args)
            commands = [call.args[0] for call in execute.call_args_list]
            self.assertEqual(len(commands), 14)  # init, 2 trains, 4 predicts, 3 aggregates, 3 teachers, eval
            aggregate = [c for c in commands if 'sparse2geo_stage1.aggregation' in c]
            teachers = [c for c in commands if c[3] == 'teacher']
            self.assertEqual(len([c for c in commands if c[3] == 'predict']), 4)
            self.assertEqual(len(aggregate), 3)
            self.assertEqual(len(teachers), 3)
            self.assertTrue(all(c[0] == 'geometry-python' for c in aggregate + teachers))
            self.assertTrue(all(c[0] == 'training-python' for c in commands if c not in aggregate + teachers))
            self.assertTrue(all(not any('scripts' in arg for arg in c) for c in commands))
            self.assertIn('--no-geometry', commands[-1])
            self.assertTrue(all(call.kwargs['check'] for call in execute.call_args_list))

    def test_subprocess_failure_stops_later_stages(self):
        args = arguments('--profile', 'betaseg', '--data-root', 'data', '--run-root', 'run',
                         '--geometry-python', 'python')
        with patch('sparse2geo_stage1.pipeline.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'train')) as execute:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
                run_pipeline(args)
            self.assertEqual(execute.call_count, 1)
