
import numpy as np

from betti_alpha import betti_alpha

# size of the removed ball, as a part of R (0 = nothing removed). Finer near the end, where corners appear.
SIZES = [0, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .88, .90, .92, .94, .96]
MIN_POINTS = 30

# "121" means b0 = 1, b1 = 2, b2 = 1.
DICTIONARY = {                              # the whole story must be exactly this
    "100>101": "ball",                      # solid -> shell, until the end
    "100>101>200": "solid_ellipsoid",                # solid -> shell -> 2 ends
    "100>200": "line",                      # -> 2 pieces
    "100>110": "disk or punctured_sphere",     # -> ring
    "101": "sphere",                        # hollow, nothing changes
    "101>200": "ellipsoid",                 # hollow -> 2 caps
    "101>110": "punctured_sphere",             # the hole was too small to see, but the bottom opens
    "110": "circle or annulus",             # the loop never breaks (solid_torus too)
    "110>100": "mobius_strip",              # the loop breaks: the strip is widest on one side only
}
# Stories with corners and rings also have short states in between, which change from cloud to cloud.
# So here the story only has to start the same and contain these states in this order. First match wins.
CONTAINS = [
    ("100>101>800", "cube"),                # solid -> shell -> 8 corners
    ("100>101>500", "pyramid (square)"),    # solid -> shell -> 5 corners
    ("100>101>400", "pyramid"),             # solid -> shell -> 4 corners
    ("100>101>220", "cylinder"),            # solid -> shell -> 2 rings (top and bottom edge)
    ("100>101>110>200", "solid_ellipsoid (3 widths)"),  # solid with 3 different widths: shell -> ring -> 2 ends
    ("100>101>110", "cylinder"),            # short cylinder: the lids open first
    ("100>101>200", "solid_ellipsoid"),
    ("101>800", "cube_surface"),            # hollow -> 8 corners
    ("101>400", "pyramid_surface"),         # hollow -> 4 corners
    ("101>220", "cylinder_surface"),        # hollow -> 2 rings
    ("110>400", "square_outline"),          # loop -> 4 corners
    ("110>220", "open_tube"),               # loop -> 2 rings
    ("120>200", "figure_eight"),            # the crossing disappears -> 2 pieces
    ("120>110>100", "punctured_torus"),     # 2 loops -> outer band -> the band breaks at the hole
    ("120>110", "disk_two_holes"),          # 2 holes -> one ring
    ("121>400", "square_torus"),            # torus -> 4 corners
    ("121>200", "sphere_two_loops"),        # -> only the 2 loops outside are left
    ("121>110", "torus"),                   # the inner side disappears -> outer band (elliptical_torus too)
]


def remove_ball(points, size):
    """Delete the points closer to the centre than size * R."""
    distance = np.linalg.norm(points - points.mean(axis=0), axis=1)
    return points[distance >= size * np.quantile(distance, 0.999)]


def betti_story(points):
    """Betti numbers for every ball size, and the short story made from them."""
    bettis = []
    for size in SIZES:
        rest = remove_ball(points, size)
        if len(rest) < MIN_POINTS:
            break
        bettis.append("".join(str(min(b, 9)) for b in betti_alpha(rest)[0]))
    story = bettis[:1]                                   # the full shape always counts
    for now, following in zip(bettis, bettis[1:]):
        if now == following and story[-1] != now:      # lasts at least 2 sizes
            story.append(now)
    return story, bettis


def contains(story, wanted):
    """Does the story start like wanted and contain all of its states in this order?"""
    wanted, rest = wanted.split(">"), iter(story)
    return story[:1] == wanted[:1] and all(state in rest for state in wanted)


def recognise(points):
    """Returns (name of the shape, story, Betti numbers for every ball size)."""
    story, bettis = betti_story(points)
    name = DICTIONARY.get(">".join(story))
    if name is None:
        name = next((name for wanted, name in CONTAINS if contains(story, wanted)), "unknown")

    # Two pairs have the same story. They differ in how far the nearest points are from the centre.
    distance = np.linalg.norm(points - points.mean(axis=0), axis=1)
    nearest = np.quantile(distance, 0.01) / np.quantile(distance, 0.999)
    if name == "disk or punctured_sphere":
        name = "disk" if nearest < 0.3 else "punctured_sphere"
    if name == "circle or annulus":
        name = "circle" if nearest > 0.85 else "annulus"
    return name, story, bettis
