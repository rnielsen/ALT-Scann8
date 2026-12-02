import importlib.util
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frame_paths import frame_files, frame_path, frame_number


class FrameStorageTests(unittest.TestCase):
    def test_boundaries_hdr_and_numeric_sort(self):
        with tempfile.TemporaryDirectory() as folder:
            for number in (100000, 27315, 1000, 999, 1):
                name = f'picture-{number:05d}.jpg'
                path = Path(frame_path(folder, name, create=True))
                self.assertEqual(path.parent.name, f'{number // 1000:04d}')
                path.touch()
                self.assertEqual(Path(frame_path(folder, f'picture-{number:05d}.3.jpg')).parent, path.parent)
            self.assertEqual([frame_number(p) for p in frame_files(folder, 'picture-?????.jpg')],
                             [1, 999, 1000, 27315, 100000])

    def test_flat_mixed_duplicate_and_unrelated_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            flat = Path(folder) / 'picture-01000.jpg'
            flat.touch()
            self.assertEqual(frame_path(folder, flat.name), str(flat))
            bucket = Path(folder) / '0001'
            bucket.mkdir()
            (bucket / flat.name).touch()
            (bucket / 'picture-01001.jpg').touch()
            for directory in ('output', 'templates'):
                p = Path(folder) / directory
                p.mkdir()
                (p / 'picture-00001.jpg').touch()
            (bucket / 'picture-01002.123.part.jpg').touch()
            self.assertEqual(frame_files(folder), [str(bucket / flat.name), str(bucket / 'picture-01001.jpg')])

    def test_base_frame_pattern_does_not_include_hdr_exposures(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('picture-01000.jpg', 'picture-01000.2.jpg', 'picture-100000.jpg'):
                Path(frame_path(folder, name, create=True)).touch()
            self.assertEqual([Path(p).name for p in frame_files(folder, 'picture-?????.jpg')],
                             ['picture-01000.jpg', 'picture-100000.jpg'])

    def test_legacy_hdr_and_other_scanner_names(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('hdrpic-01234.3.jpg', 'frame-01235.png'):
                p = Path(frame_path(folder, name, create=True))
                p.touch()
                self.assertIn(str(p), frame_files(folder))


spec = importlib.util.spec_from_file_location('scanner', ROOT / 'ALT-Scann8.py')
scanner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanner)


class CaptureSaveTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.state = patch.multiple(scanner, CurrentDir=self.folder.name, save_failure=None,
                                    save_failure_notified=False, ScanStopRequested=False)
        self.state.start()
        self.addCleanup(self.state.stop)

    def test_success_publishes_frame_and_preserves_file_extension(self):
        def save(path):
            self.assertTrue(path.endswith('.jpg'))
            Path(path).write_bytes(b'complete')
        scanner.save_frame('picture-01000.jpg', save)
        path = Path(frame_path(self.folder.name, 'picture-01000.jpg'))
        self.assertEqual(path.read_bytes(), b'complete')
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_disk_failure_removes_partial_preserves_previous_and_latches_first_error(self):
        path = Path(frame_path(self.folder.name, 'picture-01000.jpg', create=True))
        path.write_bytes(b'previous')
        def fail(destination):
            Path(destination).write_bytes(b'partial')
            raise OSError(28, 'No space left on device')
        with self.assertLogs(level='ERROR'):
            with self.assertRaises(scanner.CaptureSaveError):
                scanner.save_frame(path.name, fail)
        self.assertTrue(scanner.ScanStopRequested)
        self.assertEqual(scanner.save_failure[:2], (1000, str(path)))
        self.assertEqual(path.read_bytes(), b'previous')
        self.assertEqual(list(path.parent.iterdir()), [path])
        save = Mock()
        with self.assertRaises(scanner.CaptureSaveError):
            scanner.save_frame('picture-01001.jpg', save)
        save.assert_not_called()
        self.assertEqual(scanner.save_failure[0], 1000)

    def test_directory_creation_failure_stops_scan(self):
        (Path(self.folder.name) / '0001').write_text('blocks directory')
        with self.assertLogs(level='ERROR'), self.assertRaises(scanner.CaptureSaveError):
            scanner.save_frame('picture-01000.jpg', Mock())
        self.assertTrue(scanner.ScanStopRequested)
        self.assertEqual(scanner.save_failure[0], 1000)

    def test_failed_request_is_released_and_worker_drains_remaining_queue(self):
        q = queue.Queue()
        request = Mock()
        request.save_dng.side_effect = OSError(28, 'No space left on device')
        skipped = Mock()
        for req, number in ((request, 1000), (skipped, 1001)):
            q.put((scanner.REQUEST_TOKEN, req, number, 0, self.folder.name))
        q.put(scanner.END_TOKEN)
        with patch.multiple(scanner, ExitingApp=False, active_threads=1, FileType='dng'), self.assertLogs(level='ERROR'):
            scanner.capture_save_thread(q, threading.Event(), 1)
            self.assertEqual(scanner.active_threads, 0)
        request.release.assert_called_once()
        skipped.release.assert_called_once()
        skipped.save_dng.assert_not_called()
        self.assertEqual(q.unfinished_tasks, 0)
        self.assertEqual(scanner.save_failure[0], 1000)

    def test_ui_stops_and_reports_once_on_main_thread(self):
        scanner.save_failure = (1000, '/scan/0001/picture-01000.jpg', 'disk full')
        with patch.multiple(scanner, ScanOngoing=True, ExitingApp=False, win=Mock(), stop_scan=Mock()) as state, patch.object(scanner.tk.messagebox, 'showerror') as dialog:
            scanner.check_save_failure()
            scanner.check_save_failure()
            scanner.stop_scan.assert_called_once()
            dialog.assert_called_once()
            self.assertIn('1000', dialog.call_args.args[1])
            self.assertIn('/scan/0001/picture-01000.jpg', dialog.call_args.args[1])

    def test_failed_capture_does_not_advance_film(self):
        state = dict(ScanOngoing=True, ScanStopRequested=False, FrameDetectMode='PFD',
                     NewFrameAvailable=True, CurrentFrame=999, session_frames=0,
                     frames_to_go_str=Mock(get=lambda: ''), register_frame=Mock(),
                     capture=Mock(return_value=False), win=Mock(), send_arduino_command=Mock())
        with patch.multiple(scanner, create=True, **state):
            scanner.capture_loop()
            scanner.send_arduino_command.assert_not_called()
            scanner.win.after.assert_called_once_with(5, scanner.capture_loop)

    def test_synchronous_failure_does_not_escape_capture_callback(self):
        with patch.object(scanner, '_capture', side_effect=scanner.CaptureSaveError('failed')):
            self.assertFalse(scanner.capture('normal'))


class FastR8CaptureTests(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.TemporaryDirectory()
        self.addCleanup(self.output.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.camera = Mock()
        self.save_queue = queue.Queue()
        self.motion = Mock()
        state = dict(
            ScanOngoing=True, ScanStopRequested=False, FrameDetectMode='VFD', FilmType='R8',
            FrameStepsR8=235, r8_advance=scanner.R8Advance(235), r8_corrections=[],
            vfd_attempts_on_same_frame=0, session_frames=0, steps_submitted=False,
            FrameVCenterImageShift=0, PreviewHeight=300, CurrentFrame=0, CurrentScanStartFrame=0,
            CurrentDir=self.output.name, ConfigData={'FilmType': 'R8'}, save_failure=None,
            FileType='jpg', HdrCaptureActive=False, PiCam2PreviewEnabled=False, NegativeImage=False,
            SimulatedRun=False, CameraDisabled=False, DisableThreads=False, ExpertMode=False,
            StabilizationDelayValue=0, PreviewModuleValue=1, NewFrameAvailable=False,
            frames_to_go_str=Mock(get=lambda: ''), camera=self.camera,
            capture_save_queue=self.save_queue, capture_display_queue=queue.Queue(),
            register_frame=Mock(), scan_advance_steps=self.motion, prepare_capture_exposure=Mock(),
            scan_error_counter_value=Mock(), Scanned_Images_number=Mock(),
            scanned_Images_time_value=Mock(), scanned_Images_fps_value=Mock(), win=Mock(),
        )
        globals_patch = patch.multiple(scanner, create=True, **state)
        globals_patch.start()
        self.addCleanup(globals_patch.stop)

    def test_only_accepted_camera_photo_is_queued(self):
        from PIL import Image
        off_target = Image.new('RGB', (400, 300))
        accepted = Image.new('RGB', (400, 300))
        self.camera.capture_image.side_effect = [off_target, accepted]
        with patch.object(scanner, 'r8_visual_measurement', side_effect=[(55, 210), (12, 210)]):
            scanner.capture_loop()
            self.assertTrue(self.save_queue.empty())
            self.assertEqual(scanner.CurrentFrame, 0)
            scanner.capture_loop()
        self.assertEqual(scanner.CurrentFrame, 1)
        self.assertEqual(self.camera.capture_image.call_count, 2)
        self.assertEqual(scanner.prepare_capture_exposure.call_count, 2)
        self.assertEqual(self.save_queue.get_nowait(), (scanner.IMAGE_TOKEN, accepted, 1, 0, self.output.name))
        self.assertEqual(self.motion.call_count, 2)
        self.assertEqual(scanner.r8_corrections, [])

    def test_stationary_recheck_saves_picture_with_both_frame_lines(self):
        from PIL import Image, ImageDraw
        scanner.session_frames = 1
        scanner.r8_advance.last_pitch = 210
        image = Image.new('RGB', (400, 300), 'gray')
        draw = ImageDraw.Draw(image)
        for y in (17, 227):
            draw.rectangle((130, y, 390, y + 5), fill='black')
        self.camera.capture_image.return_value = image
        with patch.object(scanner, 'r8_visual_measurement', return_value=(-64, 210)):
            scanner.capture_loop()
            self.motion.assert_not_called()
            self.assertTrue(self.save_queue.empty())
            with self.assertLogs(level='INFO') as log:
                scanner.capture_loop()
        self.assertTrue(any('photos=2' in line for line in log.output))
        self.assertEqual(self.save_queue.get_nowait()[1], image)
        self.motion.assert_called_once()

    def test_search_cross_checks_anomalous_pitch_before_saving(self):
        scanner.ConfigData["R8AutoForward"] = True
        advance = scanner.r8_advance
        for pitch in [210, 209, 211, 210, 209]:
            advance.next_advance(0, pitch, [])
        advance.search_steps = 1
        self.camera.capture_image.side_effect = [self.search_photo(0), self.search_photo(30)]
        with patch.object(scanner, 'r8_visual_measurement', return_value=(0, 150)), \
                patch.object(scanner, 'r8_picture_bounds', side_effect=[None, (45, 255)]) as lines:
            scanner.capture_loop()
            self.assertTrue(self.save_queue.empty())
            self.assertEqual(scanner.CurrentFrame, 0)
            scanner.capture_loop()
        self.assertEqual([call.args[1] for call in lines.call_args_list], [210, 210])
        self.assertEqual(self.save_queue.get_nowait()[2], 1)
        self.assertEqual(advance.last_pitch, 210)

    def test_confirmed_short_move_on_resume_corrects_before_saving(self):
        from PIL import Image
        scanner.CurrentFrame = 3725
        self.camera.capture_image.return_value = Image.new('RGB', (400, 300))
        measurements = [(-64, 210), (-64, 210), (-88, 210), (55, 210), (8, 210)]
        with patch.object(scanner, 'r8_visual_measurement', side_effect=measurements), \
                patch.object(scanner, 'confirmed_r8_short_advance', return_value=70), \
                patch.object(scanner.tk.messagebox, 'askyesno') as prompt:
            scanner.capture_loop()
            self.motion.assert_not_called()
            scanner.capture_loop()
            self.motion.assert_called_once_with(round(0.35 * 235))
            scanner.capture_loop()
            scanner.capture_loop()
            self.assertTrue(self.save_queue.empty())
            scanner.capture_loop()
        prompt.assert_not_called()
        self.assertEqual(self.save_queue.get_nowait()[2], 3726)
        self.assertEqual(scanner.CurrentFrame, 3726)

    def test_ambiguous_resume_offers_forward_acquisition(self):
        from PIL import Image
        scanner.CurrentFrame = 3726
        self.camera.capture_image.return_value = Image.new('RGB', (400, 300))
        with patch.object(scanner, 'r8_visual_measurement', return_value=(-64, 210)), \
                patch.object(scanner, 'confirmed_r8_short_advance', return_value=None), \
                patch.object(scanner.tk.messagebox, 'askyesno', return_value=True) as prompt:
            scanner.capture_loop()
            scanner.capture_loop()
        prompt.assert_called_once()
        self.motion.assert_called_once_with(round(0.35 * 235))
        self.assertTrue(self.save_queue.empty())

    def test_checkpoint_never_saves_old_frame_on_stall_or_partial_advance(self):
        from PIL import Image
        scanner.r8_advance = scanner.R8Advance(290, check_mid_advance=True)
        scanner.CurrentFrame = 7572
        scanner.session_frames = 10
        scanner.r8_advance.next_advance(52, 1060, [])
        self.camera.capture_image.return_value = Image.new('RGB', (2028, 1520))
        with patch.object(scanner, 'r8_visual_measurement', side_effect=[
                (52, 1060), (-451, 1060), (59, 1060)]), \
                patch.object(scanner, 'confirmed_r8_short_advance') as image_match:
            for _ in range(2):
                scanner.capture_loop()
                self.assertTrue(self.save_queue.empty())
                self.assertEqual(scanner.CurrentFrame, 7572)
            scanner.capture_loop()
        image_match.assert_not_called()
        self.assertEqual(self.save_queue.get_nowait()[2], 7573)
        self.assertTrue(all(0 < args.args[0] <= 151 for args in self.motion.call_args_list[:2]))

    def search_photo(self, phase):
        from PIL import Image, ImageDraw
        image = Image.new('RGB', (400, 300), 'gray')
        draw = ImageDraw.Draw(image)
        for row in range(phase % 100 - 100, 300, 100):
            draw.rectangle((25, row, 370, row + 30), fill='white')
        return image

    def test_search_reacquires_at_limit_and_resets_for_another_loss(self):
        scanner.ConfigData["R8AutoForward"] = True
        scanner.CurrentFrame = 100
        travel = [0]
        self.motion.side_effect = lambda n: travel.__setitem__(0, travel[0] + n)
        self.camera.capture_image.side_effect = lambda _: self.search_photo(travel[0] * 3)
        limit = 3 * scanner.FrameStepsR8
        def measure(_):
            return (7, 210) if travel[0] == limit else None
        with patch.object(scanner, 'capture_info_str', Mock(), create=True), \
                patch.object(scanner, 'r8_visual_measurement', side_effect=measure), \
                patch.object(scanner.tk.messagebox, 'askyesno') as prompt:
            for _ in range(12):
                scanner.capture_loop()
                if scanner.CurrentFrame == 101:
                    break
                self.assertTrue(self.save_queue.empty())
                self.assertLessEqual(travel[0], limit)
            self.assertEqual(self.save_queue.get_nowait()[2], 101)
            self.assertEqual(scanner.r8_advance.search_steps, 0)
            log = Path(self.output.name) / "R8-auto-forward.log"
            self.assertEqual(len(log.read_text().splitlines()), 3)
            self.assertFalse(scanner.r8_advance.check_mid_advance)
            self.assertGreater(self.motion.call_args.args[0], 0.9 * scanner.FrameStepsR8)
            scanner.capture_loop()
            scanner.capture_loop()
            self.assertGreater(scanner.r8_advance.search_steps, 0)
            self.assertEqual(len(log.read_text().splitlines()), 4)
            self.assertFalse(scanner.r8_advance.check_mid_advance)
            scanner.capture_info_str.set.assert_not_called()
            self.assertEqual(scanner.CurrentFrame, 101)
        prompt.assert_not_called()
        self.assertEqual(frame_files(self.output.name), [])
        self.assertTrue((Path(self.output.name) / 'R8-review' / 'review.log').is_file())

    def test_missing_lock_stops_at_three_pitches_even_with_mid_advance_enabled(self):
        scanner.ConfigData.update(R8AutoForward=True, R8MidAdvance=True)
        scanner.r8_advance.check_mid_advance = True
        scanner.CurrentFrame = 100
        self.camera.capture_image.side_effect = lambda _: self.search_photo(self.motion.call_count * 37)
        with patch.object(scanner, 'r8_visual_measurement', return_value=None), \
                patch.object(scanner, 'capture_info_str', Mock(), create=True), \
                patch.object(scanner, 'stop_scan') as stop, patch.object(scanner.tk.messagebox, 'showwarning') as warning:
            for _ in range(16):
                scanner.capture_loop()
                if stop.called:
                    break
        stop.assert_called_once()
        self.assertIn('three frame lengths', warning.call_args.args[1])
        self.assertEqual(sum(call.args[0] for call in self.motion.call_args_list), 3 * scanner.FrameStepsR8)
        self.assertEqual(scanner.CurrentFrame, 100)
        self.assertTrue(self.save_queue.empty())
        review = Path(self.output.name) / 'R8-review'
        self.assertEqual(len(list(review.glob('*.jpg'))), self.camera.capture_image.call_count)
        self.assertEqual(len((review / 'review.log').read_text().splitlines()), self.camera.capture_image.call_count)

    def test_repeated_full_frame_probes_then_detects_stall_even_with_valid_holes(self):
        scanner.ConfigData["R8AutoForward"] = True
        image = self.search_photo(0)
        self.camera.capture_image.return_value = image
        with patch.object(scanner, 'r8_visual_measurement', return_value=(0, 210)), \
                patch.object(scanner, 'capture_info_str', Mock(), create=True), \
                patch.object(scanner, 'stop_scan') as stop, patch.object(scanner.tk.messagebox, 'showwarning') as warning:
            for _ in range(5):
                scanner.capture_loop()
        stop.assert_called_once()
        self.assertIn('did not change', warning.call_args.args[1])
        self.assertEqual(self.motion.call_count, 2)  # Normal feed, then a fractional probe.
        self.assertEqual(scanner.CurrentFrame, 1)
        self.assertEqual(self.save_queue.qsize(), 1)

    def test_suspected_repeat_saves_confirmed_full_advance_without_probe(self):
        scanner.ConfigData["R8AutoForward"] = True
        scanner.CurrentFrame = 100
        scanner.r8_advance.next_advance(0, 210, [])
        photo = self.search_photo(0)
        self.camera.capture_image.return_value = photo
        with patch.object(scanner.r8_advance, 'feed_status', return_value='probe'), \
                patch.object(scanner, 'r8_visual_measurement', return_value=(0, 210)), \
                patch.object(scanner, 'confirmed_r8_full_advance', return_value=True) as check:
            scanner.capture_loop()
        check.assert_called_once()
        self.assertEqual(self.save_queue.get_nowait()[2], 101)
        self.motion.assert_called_once()
        self.assertEqual(scanner.r8_advance.search_steps, 0)

    def test_partial_travel_then_interrupted_feed_retries_toward_same_frame(self):
        scanner.ConfigData["R8AutoForward"] = True
        advance = scanner.r8_advance
        advance.check_mid_advance = True
        positions = (0, 40, 40, 40, 65, 90)
        self.camera.capture_image.side_effect = [self.search_photo(x) for x in positions]
        with patch.object(scanner, 'r8_visual_measurement', side_effect=[
                (0, 210), (-105, 210), (-105, 210), (-105, 210), (52, 210), (5, 210)]):
            for _ in range(3):
                scanner.capture_loop()
            scanner.win.after.assert_called_with(750, scanner.capture_loop)
            target = advance.target_before_move
            scanner.capture_loop()
            self.motion.assert_called_with(round(0.25 * 235))
            self.assertEqual(advance.target_before_move, target)
            self.assertTrue(advance.feed_retried)
            self.assertEqual(scanner.CurrentFrame, 1)
            scanner.capture_loop()
            self.assertEqual(scanner.CurrentFrame, 1)
            scanner.capture_loop()
        self.assertEqual(scanner.CurrentFrame, 2)
        self.assertEqual(self.save_queue.qsize(), 2)
        self.assertFalse(advance.feed_retried)

    def test_stalled_search_retry_respects_remaining_steps_and_stops_if_still(self):
        import numpy as np
        scanner.ConfigData["R8AutoForward"] = True
        advance = scanner.r8_advance
        image = self.search_photo(0)
        self.camera.capture_image.return_value = image
        advance.moved_since_save = True
        advance.search_steps = 3 * scanner.FrameStepsR8 - 5
        advance.watch_feed(scanner.r8_motion_view(np.asarray(image)), 100)
        with patch.object(scanner, 'r8_visual_measurement', return_value=(0, 210)), \
                patch.object(scanner, 'stop_scan') as stop, patch.object(scanner.tk.messagebox, 'showwarning'):
            for _ in range(4):
                scanner.capture_loop()
        self.motion.assert_called_once_with(5)
        self.assertEqual(advance.search_steps, 3 * scanner.FrameStepsR8)
        self.assertTrue(self.save_queue.empty())
        stop.assert_called_once()

    def test_unrecoverable_overshoot_stops_before_numbering_or_saving(self):
        from PIL import Image
        scanner.session_frames = 1
        self.camera.capture_image.return_value = Image.new('RGB', (400, 300))
        with patch.object(scanner, 'r8_visual_measurement', return_value=(-60, 210)), \
                patch.object(scanner, 'stop_scan') as stop, patch.object(scanner.tk.messagebox, 'showwarning'):
            scanner.capture_loop()
            stop.assert_not_called()
            self.motion.assert_not_called()
            scanner.capture_loop()
        stop.assert_called_once()
        self.assertTrue(self.save_queue.empty())
        self.motion.assert_not_called()
        self.assertEqual(scanner.CurrentFrame, 0)


if __name__ == '__main__':
    unittest.main()
