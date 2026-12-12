"""OPEN-X Control entry point.

    python -m our_project.main                 single-arm showcase
    python -m our_project.main --scene dual    two-arm cooperation scene
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="OpenManipulator-X digital twin")
    parser.add_argument("--scene", choices=["single", "dual"], default="single")
    parser.add_argument("--page", default=None, help="start page (demos, manual, cartesian, ...)")
    parser.add_argument("--no-viewer", action="store_true", help="do not open the MuJoCo 3D window")
    parser.add_argument("--screenshot", default=None, help="render N frames, save a PNG of the panel, exit")
    parser.add_argument("--frames", type=int, default=90)
    args = parser.parse_args()

    from our_project.gui.app import App
    if args.no_viewer or args.screenshot:
        from our_project.gui import viewer as V
        V.Viewer3D.open = lambda self: None
    app = App(args.scene)
    if args.page:
        app.page = args.page
    if args.screenshot:
        _screenshot(app, args.screenshot, args.frames)
        return
    app.run()


def _screenshot(app, path, frames):
    import pygame
    from our_project.backends.sim import RealtimeClock
    rt = RealtimeClock()
    for _ in range(frames):
        events = pygame.event.get()
        app.ui.begin(events)
        app.session.step(1 / 60)
        app.draw()
        app.ui.end()
        pygame.display.flip()
    pygame.image.save(app.window, path)
    pygame.quit()


if __name__ == "__main__":
    main()
