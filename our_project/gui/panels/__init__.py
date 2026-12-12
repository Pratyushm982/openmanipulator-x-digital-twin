"""Page router."""
from our_project.gui.panels import motion, program, system


def draw_page(app, ui, rect):
    pages = {
        "manual": motion.manual,
        "cartesian": motion.cartesian,
        "workspace": motion.workspace,
        "waypoints": program.waypoints,
        "teach": program.teach,
        "pick": program.pick_place,
        "scene": system.scene,
        "demos": system.demos,
        "hardware": system.hardware,
    }
    pages.get(app.page, motion.manual)(app, ui, rect)
