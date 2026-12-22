import unittest
from unittest.mock import patch

import glfw

from studio import Studio
from studio_ui import UI


class ViewportTest(unittest.TestCase):
    @patch("glfw.get_window_size", return_value=(900, 610))
    @patch("glfw.get_cursor_pos")
    def test_drag_bounds(self, cursor, size):
        app = Studio.__new__(Studio)
        app.ui = UI()
        app.ui.layout(1800, 1220)
        for button in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            for x, y, inside in [
                (250, 200, True),
                (250, 609, True),
                (250, 10, False),
                (890, 200, False),
            ]:
                cursor.return_value = (x, y)
                app.click(None, button, glfw.PRESS, 0)
                self.assertEqual(app.drag, (x, y, button) if inside else None)
                app.click(None, button, glfw.RELEASE, 0)
                self.assertIsNone(app.drag)
