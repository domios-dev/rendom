//! The kinds of looks a scene may name, their values, units, ranges and defaults.

use rendom_core::{Error, Failure, Knob, Name, Setting};
use rendom_scene::{BANDS, FrameState, Look, Scene};
use rendom_shading::params::{self, ParamSet, Value};
use rendom_shading::{Kind, param_block, param_set};
use std::collections::BTreeMap;

param_block! {
    /// A material without a pattern.
    Plain {
        colour:    colour "linear", 0.0 to 1.0, [[0.18, 0.18, 0.18]], "base surface colour in linear light";
        roughness: number "share", 0.03 to 1.0, [0.6], "0.03 is a mirror, 1 is chalk";
        metal:     number "share", 0.0 to 1.0, [0.0], "0 is stone or paint, 1 is bare metal whose reflections carry its colour";
        mirror:    number "share", 0.0 to 0.2, [0.04], "how much it mirrors, seen from straight above";
        chalk:     number "share", 0.0 to 1.0, [0.3], "how flat and dusty the colour looks from the side";
        rim_receiver: number "switch", 0.0 to 1.0, [0.0], "1 marks this material for a restricted screen-space rim";
        glow:      colour "linear", 0.0 to 25.0, [[0.0, 0.0, 0.0]], "light of its own";
        snow:      number "share", 0.0 to 1.0, [0.0], "snow on what looks up: 0 none, 0.5 on flat places, 1 on roofs as well";
    }
}
param_block! {
    /// What a file of triangles says of its own surface, and how it is changed.
    Mesh {
        tint:      colour "linear", 0.0 to 4.0, [[1.0, 1.0, 1.0]], "multiplies the colours of the file";
        roughness: number "times", 0.0 to 4.0, [1.0], "multiplies the roughness of the file";
        glow:      number "times", 0.0 to 25.0, [1.0], "multiplies what glows in the file; 0 puts it out";
        mirror:    number "share", 0.0 to 0.2, [0.04], "how much it mirrors, seen from straight above";
        chalk:     number "share", 0.0 to 1.0, [0.0], "how flat and dusty the colour looks from the side";
        snow:      number "share", 0.0 to 1.0, [0.0], "snow on what looks up: 0 none, 0.5 on flat places, 1 on roofs as well";
    }
}
param_block! {
    /// A light far away: all its rays run the same way.
    Far {
        //                 unit                      range              key                  rim
        direction: colour "1", -1000.0 to 1000.0, [[-0.80, 0.42, 0.36], [0.62, 0.74, 0.30]], "points to the light; any length";
        colour:    colour "linear", 0.0 to 10.0, [[0.62, 0.80, 1.0], [0.45, 0.68, 1.0]], "colour of the light";
        strength:  number "1", 0.0 to 30.0, [1.0, 0.6], "what a white matte face turned to it shows";
        size:      number "degrees", 0.05 to 90.0, [2.5, 6.0], "how wide it looks; wide lights give soft shadows";
        aim:       colour "m", -100000.0 to 100000.0, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "the middle of its pool of light";
        pool:      number "m", 0.01 to 10000000.0, [1000000.0, 1000000.0], "radius of its pool of light";
        pool_edge: number "share", 0.001 to 1.0, [0.5, 0.5], "how much of the pool is its soft edge";
        shape:     number "share", 0.0 to 1.0, [0.0, 0.0], "0: light falls off as on real matte faces; 1: clear shapes of light and shadow";
        draw:      number "1", 0.0 to 20.0, [0.0, 0.0], "a line of this light where a rounded form turns away from the camera; a flat face seen from the front has none";
        glint:     number "share", 0.0 to 1.0, [1.0, 1.0], "how bright water and mirrors show this light: 0 where they show the moon in its place";
        edges:     number "1", 0.0 to 5.0, [0.0, 0.0], "a thin line of this light on the edges of each stone that lead towards it, also on the dark side";
        edge_wide: number "m", 0.005 to 0.2, [0.03, 0.03], "width of these lines on the stone";
        draw_wide: number "share", 0.02 to 1.0, [0.30, 0.30], "how far this line reaches into the form";
        screen_width: number "pixels", 0.0 to 6.0, [0.0, 0.0], "width inside the lit silhouette of a mesh; 0 switches the screen-space line off";
        screen_falloff: number "share", 0.0 to 1.0, [0.0, 0.0], "taper the line as the silhouette turns away from the light";
        screen_aim: number "share", 0.0 to 1.0, [0.0, 0.0], "for the screen-space line, blend from the light direction to a point at aim";
        screen_depth_gap: number "m", 0.0 to 5.0, [0.0, 0.0], "minimum separation behind the line, so close neighbors do not receive a line between them";
        screen_marked: number "switch", 0.0 to 1.0, [0.0, 0.0], "1 draws the screen-space line only on meshes with rim_receiver enabled";
        screen_light: number "share", 0.0 to 1.0, [0.0, 0.0], "how strongly the screen-space line follows shadowed light reaching the surface; 0 uniform, 1 only where beams and lamps reach";
        aside: number "degrees", -180.0 to 180.0, [0.0, 0.0], "turns a light that names a thing (`lights`, `behind`) to the right of it, seen by the camera";
        above: number "degrees", -90.0 to 90.0, [0.0, 0.0], "the same upwards";
    }
}
param_block! {
    /// A lamp with a cone of light, whose beam is seen in the fog.
    Spot {
        place:    colour "m", -100000.0 to 100000.0, [[0.0, -6.0, 8.0]], "where the lamp hangs";
        target:   colour "m", -100000.0 to 100000.0, [[0.0, 0.0, 0.0]], "where it points to";
        colour:   colour "linear", 0.0 to 10.0, [[1.0, 0.72, 0.45]], "colour of the light";
        strength: number "1", 0.0 to 30.0, [1.0], "what a white matte face at the target shows";
        angle:    number "degrees", 0.5 to 170.0, [24.0], "how wide the whole cone opens";
        edge:     number "share", 0.001 to 1.0, [0.35], "how much of the cone is its soft edge";
        size:     number "m", 0.0 to 100.0, [0.10], "radius of the lamp; large lamps give soft shadows";
        beam:     number "1", 0.0 to 100.0, [1.0], "how strong the beam is in the fog";
        aside: number "degrees", -180.0 to 180.0, [-35.0], "turns a light that names a thing (`lights`, `behind`) to the right of it, seen by the camera";
        above: number "degrees", -90.0 to 90.0, [35.0], "the same upwards";
    }
}
param_block! {
    /// A small glowing ball that is not seen itself.
    Small {
        place:    colour "m", -100000.0 to 100000.0, [[0.0, 0.0, 1.0]], "where it is";
        colour:   colour "linear", 0.0 to 10.0, [[1.0, 0.56, 0.24]], "colour of the light";
        strength: number "1", 0.0 to 500.0, [1.0], "what a white matte face shows one metre away";
        size:     number "m", 0.001 to 100.0, [0.05], "radius; large ones give soft shadows";
        aside: number "degrees", -180.0 to 180.0, [-35.0], "turns a light that names a thing (`lights`, `behind`) to the right of it, seen by the camera";
        above: number "degrees", -90.0 to 90.0, [35.0], "the same upwards";
    }
}
param_block! {
    /// What is behind everything. It also lights the scene a little.
    Sky {
        low:       colour "linear", 0.0 to 10.0, [[0.0150, 0.0230, 0.0370]], "at the horizon";
        high:      colour "linear", 0.0 to 10.0, [[0.0016, 0.0026, 0.0044]], "straight above";
        fall:      number "1", 0.05 to 10.0, [0.50], "how slowly it goes from low to high; below 1 it darkens early";
        glow:      colour "linear", 0.0 to 10.0, [[0.0, 0.0, 0.0]], "a wide glow in the sky";
        glow_way:  colour "1", -1000.0 to 1000.0, [[0.0, 1.0, 0.1]], "points to the middle of this glow; any length";
        glow_size: number "degrees", 0.5 to 180.0, [22.0], "radius of this glow";
        fill:      colour "linear", 0.0 to 10.0, [[0.0, 0.0, 0.0]], "light from everywhere that colours the shadows";
        fill_up:   number "share", 0.0 to 1.0, [0.6], "how much more of it comes from above than from below";
        dawn:      number "share", 0.0 to 1.0, [0.0], "0 is the night of the values above, 1 the dawn of those below; made for a track";
        dawn_low:  colour "linear", 0.0 to 10.0, [[0.21, 0.120, 0.070]], "at the horizon, at dawn";
        dawn_high: colour "linear", 0.0 to 10.0, [[0.012, 0.030, 0.080]], "straight above, at dawn";
        dawn_glow: colour "linear", 0.0 to 10.0, [[0.62, 0.27, 0.075]], "the wide glow, at dawn";
        dawn_fill: colour "linear", 0.0 to 10.0, [[0.026, 0.034, 0.060]], "light from everywhere, at dawn";
    }
}
param_block! {
    /// The moon: a glowing disc in the sky, behind the fog. It is only seen; its light is that of the key.
    Moon {
        bright: number "1", 0.0 to 20.0, [0.0], "brightness of the disc";
        way:    colour "1", -1000.0 to 1000.0, [[-0.25, 1.0, 0.30]], "points to the moon; any length; give the key the same direction to light the scene from there";
        size:   number "degrees", 0.05 to 60.0, [2.4], "how wide the disc looks; the real one has 0.5";
        turn:   number "degrees", -360.0 to 360.0, [0.0], "turns the ball, so that it shows another side";
        soft:   number "share", 0.0 to 1.0, [0.0], "how softly the disc ends: 0 a sharp edge, 0.1 as through thin cloud, 1 a ball of light";
        colour: colour "linear", 0.0 to 10.0, [[0.86, 0.93, 1.0]], "colour of the disc and its glow";
        marks:  number "share", 0.0 to 1.0, [0.35], "how clear the grey plains on it are";
        halo:   number "share", 0.0 to 10.0, [0.06], "the glow around it in the sky and in the fog, against the disc";
        halo_size: number "degrees", 0.1 to 180.0, [9.0], "radius of this glow";
        aside: number "degrees", -180.0 to 180.0, [0.0], "where a moon that stands `behind` a thing is, right of its middle";
        above: number "degrees", -90.0 to 90.0, [0.0], "the same upwards";
    }
}
param_block! {
    /// Fog. Densities are the share of light lost for each metre.
    Fog {
        colour:     colour "linear", 0.0 to 10.0, [[0.0150, 0.0230, 0.0370]], "what thick fog shows without any lamp";
        dawn_colour: colour "linear", 0.0 to 10.0, [[0.050, 0.046, 0.058]], "the same at dawn; `dawn` of the sky leads there";
        haze:       number "1/m", 0.0 to 0.2, [0.0004], "density everywhere, so that far things fade";
        floor:      number "m", -100000.0 to 100000.0, [0.0], "height of the water or ground the dense layer lies on";
        dense:      number "1/m", 0.0 to 2.0, [0.02], "density of the dense layer at its foot";
        height:     number "m", 0.01 to 500.0, [2.5], "how high the ground mist rises before fading out";
        patches:    number "share", 0.0 to 1.0, [0.6], "how uneven the dense layer is";
        patch_size: number "m", 0.05 to 100000.0, [18.0], "size of these patches";
        bands:      number "1/m", 0.0 to 2.0, [0.0], "density of thin bands higher up";
        band_low:   number "m", -100000.0 to 100000.0, [10.0], "lowest height of the bands";
        band_high:  number "m", -100000.0 to 100000.0, [20.0], "greatest height of the bands";
        band_thick: number "m", 0.01 to 500.0, [2.0], "thickness of a band";
        band_size:  number "m", 0.05 to 100000.0, [40.0], "length of a band";
        drift:      number "m/s", 0.0 to 50.0, [0.4], "speed of patches and bands";
        drift_way:  number "degrees", -360.0 to 360.0, [20.0], "where they go, from x towards y";
        key:        number "1", 0.0 to 10.0, [1.0], "how strongly key and rim light the fog";
        shafts:     number "1", 0.0 to 6.0, [0.0], "how dark the shafts are that things throw through fog lit by key, rim or moon: 0 none, 1 as in real air, 4 drawn clearly";
        forward:    number "share", -0.95 to 0.95, [0.45], "0: fog glows alike to all sides; near 1: mostly towards the light";
        glow:       number "share", 0.0 to 10.0, [1.0], "how much of the glow of the sky thick or far fog shows";
        halo:       number "1/m", 0.0 to 2.0, [0.02], "the glow around small lamps, as in fog of this density";
        halo_size:  number "m", 0.01 to 500.0, [3.0], "radius of this glow";
        far:        number "m", 1.0 to 100000.0, [4000.0], "the fog ends here";
        cold:       number "1", 0.0 to 1.0, [0.0], "terrain-following fog with a soft top; enabled by air.cold_fog";
        froxel:     number "0 or 1", 0.0 to 1.0, [0.0], "1 evaluates this fog in the unified 3D froxel grid with shadowed lamps and multi-scattering";
    }
}
param_block! {
    /// A 3D air volume: local fog bank, cloud layer, cumulus, storm front, smoke or steam.
    Volume {
        dense:         number "1/m", 0.0 to 10.0, [0.08], "optical density (extinction per metre); 0 off, 0.05 mist, 0.5 thick smoke";
        albedo:        colour "linear", 0.0 to 1.0, [[0.92, 0.94, 0.97]], "scattering colour of the air; white for clouds and steam, dark grey for soot";
        absorb:        number "share", 0.0 to 1.0, [0.0], "extra light absorption (soot); 0 pure scatter, 0.7 dark smoke";
        forward:       number "share", -0.9 to 0.95, [0.55], "forward scattering lobe towards lights (beams and cloud silver lining)";
        back:          number "share", -0.9 to 0.95, [-0.25], "back scattering lobe for soft sunlit clouds";
        multi_scatter: number "share", 0.0 to 2.0, [0.85], "internal multi-scattering glow so thick air stays luminous instead of grey";
        detail:        number "share", 0.0 to 1.0, [0.65], "billow and cauliflower edge erosion";
        scale:         number "m", 0.1 to 5000.0, [12.0], "base feature size of wisps and billows in metres";
        coverage:      number "share", 0.0 to 1.0, [0.65], "how much of the volume fills with clouds or patches; 0 clear, 1 solid";
        softness:      number "share", 0.01 to 1.0, [0.25], "edge feathering; low for carved clouds, high for gentle mist";
        height_fall:   number "share", 0.0 to 1.0, [0.35], "vertical shaping; low for uniform fog, high for flat-bottomed clouds or ground-hugging mist";
        anvil:         number "share", 0.0 to 1.0, [0.0], "top-spreading anvil shelf for towering storm clouds";
        stylise:       number "share", 0.0 to 1.0, [0.0], "0 naturalistic air, 1 carved or painted storybook cumulus";
        shadow:        number "share", 0.0 to 2.0, [1.0], "self-shadowing and shadow cast onto ground and lower air";
        wind:          number "times", 0.0 to 5.0, [1.0], "how strongly scene wind drifts, tears and wakes this volume";
        rise:          number "m/s", -20.0 to 20.0, [0.0], "upward buoyancy drift for smoke, steam and rising cumulus";
        curl:          number "share", 0.0 to 2.0, [0.35], "swirling wind turbulence and curling at edges";
        embers:        number "1", 0.0 to 20.0, [0.0], "glowing embers or firelight inside thick smoke";
        ember_colour:  colour "linear", 0.0 to 10.0, [[1.0, 0.30, 0.04]], "colour of the embers or inner glow";
        ambient:       number "share", 0.0 to 4.0, [1.0], "sky and probe-grid bounced light inside the volume";
        mode:          number "0 to 2", 0.0 to 2.0, [0.0], "0 volumetric fog/mist, 1 cloud, 2 thick smoke/steam";
    }
}
param_block! {
    /// The light a pane gives to what is around it.
    Cast {
        cast: number "1", 0.0 to 20.0, [1.0], "light on stones, fog and water against the brightness of the pane; 0: it only glows";
    }
}
param_block! {
    /// Glass with a picture behind it that shines by itself.
    Screen {
        bright: number "1", 0.0 to 20.0, [1.0], "1 shows the colours of the source as they are, up to near white; more burns out, 0 is switched off";
        gloss:  number "share", 0.0 to 1.0, [0.15], "how much the glass mirrors what is before it: 0 dull, 1 bare window glass";
        cast:   number "1", 0.0 to 100.0, [1.0], "light on what is around it against the brightness of the picture: 1 as a real screen, 10 for a dark film that is to light a room, 0 it only glows";
        frame:  colour "linear", 0.0 to 1.0, [[0.012, 0.012, 0.013]], "colour of its back and its sides";
        offset_x: number "screens", -100.0 to 100.0, [0.0], "shifts the picture horizontally across the face; a track slides it like a scroll";
        offset_y: number "screens", -100.0 to 100.0, [0.0], "shifts the picture vertically along the face; a track slides it like a scroll";
        clear:  number "share", 0.0 to 1.0, [0.0], "0 opaque screen, 1 clear glass showing the room behind where the picture is dark, with glowing edges";
    }
}
param_block! {
    /// Points in the air, drawn by `rendom-dust`.
    Dust {
        bright:  number "1", 0.0 to 4.0, [1.0], "how much light the grains throw back; 0 none, equal steps look alike";
        size:    number "times", 0.25 to 4.0, [1.0], "how large they are, against the radius in the table";
        colour:  colour "linear", 0.0 to 1.0, [[0.85, 0.85, 0.85]], "their colour; multiplies that of the table";
        glow:    number "1", 0.0 to 6.0, [0.0], "light of their own, as embers and sparks have it; above about 3 large grains burn to white and little more is seen";
        soft:    number "share", 0.0 to 1.0, [1.0], "0 large near grains have a clear edge, 1 they are soft all over";
        streak:  number "times", 0.0 to 4.0, [1.0], "length of the stroke a moving grain leaves while the shutter is open; 0 a dot, 1 as a real camera shows it";
        forward: number "share", -0.8 to 0.8, [0.5], "0 grains look alike from all sides, near 1 they shine up with the light behind them";
        near:    number "m", 0.0 to 100.0, [1.0], "grains nearer to the camera than this fade out";
        screen_radius: number "px", 1.0 to 64.0, [64.0], "projected grain radius at which it has faded away, before lens blur";
        mirror:  number "share", 0.0 to 1.0, [1.0], "how much of them level water shows";
        thin:    number "share", 0.0 to 1.0, [0.0], "how a grain goes that vanishes: 0 it gets smaller, 1 it stays as wide and gets fainter, as dust of stone does";
    }
}
param_block! {
    /// What lies on a material.
    Cover {
        snow: number "share", 0.0 to 1.0, [0.0], "snow on what looks up: 0 none, 0.5 on flat places, 1 on roofs as well";
    }
}
param_block! {
    /// How the light paths are followed.
    Sampling {
        bounces: number "count", 0.0 to 6.0, [2.0], "how many times light bounces between surfaces";
        dots:    number "1", 0.05 to 1000.0, [3.0], "the brightest light one path may bring over a reflection; takes single bright dots away";
        focus:   number "0 to 1", 0.0 to 1.0, [0.0], "sends samples to where the noise is, such as windows in water, and away from calm sky: 1 quicker and a cleaner picture, 0 all pixels alike";
        soften:  number "share", 0.0 to 1.0, [0.0], "smooths the light matte faces get from all around, along each face; colours, lamps, shadows and mirrors stay sharp";
        calm_water: number "0 to 2", 0.0 to 2.0, [0.0], "up to 1 spreads single bright dots in water and mirrors over the pixels beside them; from 1 to 2 also evens the grain in streaks on rough water. No light is lost, clear images stay";
        half_air: number "0 or 1", 0.0 to 1.0, [0.0], "evaluates fog and shafts at half resolution with depth-aware bilateral upsampling: 1 quicker fog with sharp silhouettes, 0 full resolution";
        still:   number "0 or 1", 0.0 to 1.0, [0.0], "noise on resting things while the camera stands still: 1 keeps the grain still, 0 lets it change each frame";
        bake:    number "0 or 1", 0.0 to 1.0, [0.0], "what dull surfaces reflect: 1 calmer and faster on resting stones, 0 live bounce every frame";
    }
}

param_set! {
    /// The values of this crate; those of the materials and of the finish are in `rendom_shading::Look`.
    Own {
        plain: Plain[0],
        mesh: Mesh[0],
        slate: Cover[0],
        honey: Cover[0],
        rock: Cover[0],
        metal: Cover[0],
        key: Far[0],
        rim: Far[1],
        spot: Spot[0],
        small: Small[0],
        sky: Sky[0],
        moon: Moon[0],
        fog: Fog[0],
        pane: Cast[0],
        screen: Screen[0],
        dust: Dust[0],
        volume: Volume[0],
        finish: Sampling[0],
    }
}
param_set! {
    /// Light and air of one moment, in one buffer.
    LookStage { key: Far[0], rim: Far[1], sky: Sky[0], moon: Moon[0], fog: Fog[0], sampling: Sampling[0] }
}

/// The values of one look: this crate's and those of `rendom-shading`, of which only the groups of its kind count.
#[derive(Clone, Copy, Debug, Default)]
pub struct Block {
    pub own: Own,
    pub shading: rendom_shading::Look,
}

/// A kind of look.
#[derive(Clone, Copy, Debug)]
pub struct LookKind {
    /// Its name in a scene.
    pub name: &'static str,
    group: &'static str,
    /// What it is, in a few words.
    pub about: &'static str,
    /// The values to turn first, the most telling one at the front; at most seven.
    pub first: &'static [&'static str],
}

const fn kind(
    name: &'static str,
    group: &'static str,
    about: &'static str,
    first: &'static [&'static str],
) -> LookKind {
    LookKind {
        name,
        group,
        about,
        first,
    }
}

/// The one kind that shows a picture out of a file.
pub const SCREEN: &str = "material.screen";

/// The one kind that points are made of.
pub const DUST: &str = "material.dust";

/// Every kind.
pub const KINDS: [LookKind; 23] = [
    kind(
        "material.slate",
        "slate",
        "blue grey layered stone",
        &[
            "soaked",
            "colour_light",
            "colour_dark",
            "tone_spread",
            "hew_depth",
            "split_dark",
            "snow",
        ],
    ),
    kind(
        "material.honey",
        "honey",
        "warm sandstone",
        &[
            "colour_light",
            "colour_dark",
            "tone_spread",
            "mottle",
            "hew_depth",
            "chip_share",
            "snow",
        ],
    ),
    kind(
        "material.rock",
        "rock",
        "the rock of the island",
        &[
            "soaked",
            "colour_light",
            "colour_dark",
            "hew_size",
            "hew_depth",
            "snow",
        ],
    ),
    kind(
        "material.water",
        "water",
        "black water with ripples",
        &[
            "ripple_height",
            "ripple_size",
            "dark",
            "roughness",
            "patches",
            "wind",
            "colour",
        ],
    ),
    kind(
        "material.pane",
        "pane",
        "a window with warm light behind it; also a small light",
        &[
            "glow",
            "warmth",
            "cast",
            "lit",
            "flare",
            "dark_share",
            "flame_size",
        ],
    ),
    kind(
        SCREEN,
        "screen",
        "a glowing screen with a picture or a video on its front",
        &["bright", "cast", "gloss", "frame"],
    ),
    kind(
        "material.metal",
        "metal",
        "forged iron",
        &["colour", "roughness", "scale", "hammer_depth"],
    ),
    kind(
        "material.plain",
        "plain",
        "one colour without a pattern",
        &["colour", "roughness", "glow"],
    ),
    kind(
        rendom_scene::OWN_COLOURS,
        "mesh",
        "the colours, roughness, glow and pictures of a .glb file; a mesh without a look has it",
        &["tint", "roughness", "glow"],
    ),
    kind(
        "material.dust",
        "dust",
        "points in the air: dust, snow, sparks, spray",
        &["bright", "size", "colour", "glow", "streak", "forward"],
    ),
    kind(
        "material.film",
        "",
        "the film's own shader; its values are its own",
        &[],
    ),
    kind(
        "light.key",
        "key",
        "the main light, far away; at most one",
        &[
            "direction",
            "strength",
            "colour",
            "shape",
            "size",
            "pool",
            "aim",
        ],
    ),
    kind(
        "light.rim",
        "rim",
        "the light that draws the outline, far away; at most one",
        &[
            "direction",
            "strength",
            "draw",
            "edges",
            "draw_wide",
            "screen_width",
            "colour",
        ],
    ),
    kind(
        "light.spot",
        "spot",
        "a lamp with a beam",
        &[
            "place", "target", "strength", "colour", "angle", "beam", "edge",
        ],
    ),
    kind(
        "light.small",
        "small",
        "a small lamp",
        &["place", "strength", "colour"],
    ),
    kind(
        "light.sky",
        "sky",
        "what is behind everything; at most one",
        &["low", "high", "glow", "glow_way", "glow_size", "fill"],
    ),
    kind(
        "light.moon",
        "moon",
        "a glowing disc in the sky; at most one",
        &[
            "bright",
            "way",
            "size",
            "soft",
            "halo",
            "halo_size",
            "marks",
        ],
    ),
    kind(
        "air.fog",
        "fog",
        "fog; at most one",
        &[
            "dense", "height", "shafts", "key", "patches", "colour", "haze",
        ],
    ),
    kind(
        "air.cold_fog",
        "fog",
        "dense cold fog that runs close to the ground",
        &["dense", "height", "key", "colour", "far"],
    ),
    kind(
        "air.volume",
        "volume",
        "a named 3D volume of mist or fog lit by sun, lamps and bounce",
        &["dense", "albedo", "forward", "multi_scatter", "detail", "scale", "wind"],
    ),
    kind(
        "air.cloud",
        "volume",
        "a 3D cloud deck, storm front, cumulus or moulded cloud that hides and shades",
        &["dense", "coverage", "detail", "scale", "stylise", "anvil", "shadow"],
    ),
    kind(
        "air.smoke",
        "volume",
        "thick smoke, steam or dust that hides what stands behind it, with optional embers",
        &["dense", "albedo", "absorb", "embers", "rise", "detail", "scale"],
    ),
    kind(
        "picture.finish",
        "finish",
        "tone curve, bloom, grain and sampling; at most one",
        &["exposure", "contrast", "bloom", "grain"],
    ),
];

/// The group of values of a kind, `None` for an unknown one.
fn group(kind: &Name) -> Option<&'static str> {
    KINDS
        .iter()
        .find(|k| k.name == kind.as_str())
        .map(|k| k.group)
}

/// `finish` is called `post` in `rendom-shading`.
fn there(group: &str) -> &str {
    if group == "finish" { "post" } else { group }
}

fn refused(code: &str, message: String, next: String) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// Every knob of a built-in look kind, with the first knobs at the front (`fine == false`).
pub fn knobs(kind: &str) -> Vec<Knob> {
    let Some(k) = KINDS.iter().find(|k| k.name == kind) else {
        return Vec::new();
    };
    if k.group.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(usize, Knob)> = Vec::new();
    if matches!(k.group, "slate" | "rock") {
        let knob = params::soaked_knob();
        let place = k.first.iter().position(|f| *f == knob.name.as_ref());
        out.push((place.unwrap_or(usize::MAX), knob));
    }
    for r in params::rows::<Own>()
        .filter(|r| r.group.name == k.group)
        .chain(params::rows::<rendom_shading::Look>().filter(|r| r.group.name == there(k.group)))
    {
        let place = k.first.iter().position(|f| *f == r.field.name);
        let fine = place.is_none();
        out.push((
            place.unwrap_or(usize::MAX),
            r.field.to_knob(r.group.column, fine),
        ));
    }
    out.sort_by_key(|(place, _)| *place);
    out.into_iter().map(|(_, knob)| knob).collect()
}

/// All values as Markdown, one table for each kind. Those to turn first are in bold.
pub fn table() -> String {
    let mut out = String::new();
    let own = params::table::<Own>();
    let shading = params::table::<rendom_shading::Look>();
    for k in KINDS {
        let group = k.group;
        out += &format!("## `{}`: {}\n\n", k.name, k.about);
        if group.is_empty() {
            continue;
        }
        out += "| Value | Unit | Range | Default | Meaning |\n|---|---|---|---|---|\n";
        let mut lines: Vec<(usize, String)> = Vec::new();
        if matches!(group, "slate" | "rock") {
            let sk = params::soaked_knob();
            let place = k.first.iter().position(|f| *f == sk.name.as_ref());
            let row = format!("{} | {} | 0 to 1 | 0 | {} |", sk.name, sk.unit, sk.see);
            lines.push(match place {
                Some(place) => (
                    place,
                    format!("| **`{}`**{}", sk.name, &row[sk.name.len()..]),
                ),
                None => (
                    usize::MAX,
                    format!("| `{}`{}", sk.name, &row[sk.name.len()..]),
                ),
            });
        }
        for (text, group) in [(&own, group), (&shading, there(group))] {
            let start = format!("| `{group}.");
            for line in text.lines().filter_map(|l| l.strip_prefix(&start)) {
                let name = line.split('`').next().unwrap_or_default();
                let place = k.first.iter().position(|f| *f == name);
                lines.push(match place {
                    // the values to turn first stand at the top, in bold
                    Some(place) => (place, format!("| **`{}", line.replacen('`', "`**", 1))),
                    None => (usize::MAX, format!("| `{line}")),
                });
            }
        }
        lines.sort_by_key(|l| l.0);
        for (_, line) in lines {
            out += &line;
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

/// Sets one value of a look, wherever it belongs.
fn set(block: &mut Block, group: &str, name: &str, numbers: &[f32]) -> Result<(), Error> {
    if name == "soaked" && matches!(group, "slate" | "rock") {
        let [v] = numbers else {
            return Err(refused(
                "look.wrong_form",
                format!("\"soaked\" has {} numbers", numbers.len()),
                "give it 1".into(),
            ));
        };
        let done = if group == "slate" {
            params::apply_soaked(&mut block.shading.slate, 0, *v)
        } else {
            params::apply_soaked(&mut block.shading.rock, 2, *v)
        };
        return done.map_err(|e| refused("look.outside_range", e.message, e.next));
    }
    let own = format!("{group}.{name}");
    let shading = format!("{}.{name}", there(group));
    let in_own = params::rows::<Own>().find(|r| r.is(&own));
    let in_shading = params::rows::<rendom_shading::Look>().find(|r| r.is(&shading));
    let Some(row) = in_own.or(in_shading) else {
        let mut known: Vec<&str> = params::rows::<Own>()
            .filter(|r| r.group.name == group)
            .chain(params::rows::<rendom_shading::Look>().filter(|r| r.group.name == there(group)))
            .map(|r| r.field.name)
            .collect();
        if matches!(group, "slate" | "rock") {
            known.push("soaked");
        }
        known.sort_by_key(|k| {
            (
                edit_distance(k, name),
                std::cmp::Reverse(alike(k, name)),
                *k,
            )
        });
        return Err(Error::new(
            Failure::NotFound,
            "look.unknown_value",
            format!("there is no value \"{name}\""),
            format!("nearest names: {}", known[..known.len().min(4)].join(", ")),
        ));
    };
    let value = match (row.field.kind, numbers) {
        (Kind::Number, [v]) => Value::Number(*v),
        (Kind::Colour, [x, y, z]) => Value::Colour([*x, *y, *z]),
        (kind, _) => {
            return Err(refused(
                "look.wrong_form",
                format!("\"{name}\" has {} numbers", numbers.len()),
                format!("give it {}", kind.words()),
            ));
        }
    };
    let done = if in_own.is_some() {
        block.own.set(&own, value)
    } else {
        block.shading.set(&shading, value)
    };
    done.map_err(|e| refused("look.outside_range", e.message, e.next))
}

/// Length of the longest common part, for the nearest names.
pub(crate) fn alike(a: &str, b: &str) -> usize {
    let start = a.bytes().zip(b.bytes()).take_while(|(a, b)| a == b).count();
    let part = b
        .split('_')
        .filter(|p| p.len() > 2 && a.contains(p))
        .count();
    start + 3 * part
}

/// The three of these names that are written most like this one.
pub fn nearest<'a>(name: &str, known: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut known: Vec<&str> = known.collect();
    known.sort_by_key(|k| (edit_distance(k, name), *k));
    known.truncate(3);
    known
}

/// Levenshtein edit distance (ASCII-lowercased), for ranking nearest knob and kind names.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<u8> = a.bytes().map(|c| c.to_ascii_lowercase()).collect();
    let b: Vec<u8> = b.bytes().map(|c| c.to_ascii_lowercase()).collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ac) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// The values of a look, with the tracks of this moment in place of its own.
pub fn block(name: &Name, look: &Look, tracks: &BTreeMap<Name, f32>) -> Result<Block, Error> {
    let Some(group) = group(&look.kind) else {
        let mut known: Vec<&str> = KINDS.iter().map(|k| k.name).collect();
        known.sort_by_key(|k| (edit_distance(k, look.kind.as_str()), *k));
        return Err(Error::new(
            Failure::NotFound,
            "look.unknown_kind",
            format!("look \"{name}\": there is no kind \"{}\"", look.kind),
            format!("nearest kinds: {}", known[..known.len().min(4)].join(", ")),
        ));
    };
    let mut block = Block::default();
    if look.kind.as_str() == "air.cold_fog" {
        let fog = &mut block.own.fog;
        fog.cold = 1.0;
        fog.colour = [0.133, 0.171, 0.221];
        fog.dawn_colour = fog.colour;
        fog.dense = 1.48;
        fog.height = 0.34;
        fog.patch_size = 0.83;
        fog.patches = 0.82;
        fog.drift = 0.0;
        fog.drift_way = 90.0;
        fog.haze = 0.001;
        fog.key = 1.18;
        fog.glow = 0.26;
        fog.forward = 0.22;
        fog.halo = 0.0;
        fog.far = 18.0;
    } else if look.kind.as_str() == "air.cloud" {
        let v = &mut block.own.volume;
        v.mode = 1.0;
        v.dense = 0.045;
        v.albedo = [0.97, 0.98, 1.0];
        v.absorb = 0.0;
        v.forward = 0.68;
        v.back = -0.25;
        v.multi_scatter = 1.05;
        v.detail = 0.72;
        v.scale = 180.0;
        v.coverage = 0.58;
        v.softness = 0.18;
        v.height_fall = 0.65;
        v.shadow = 1.0;
    } else if look.kind.as_str() == "air.smoke" {
        let v = &mut block.own.volume;
        v.mode = 2.0;
        v.dense = 0.85;
        v.albedo = [0.42, 0.43, 0.45];
        v.absorb = 0.35;
        v.forward = 0.38;
        v.back = -0.15;
        v.multi_scatter = 0.70;
        v.detail = 0.78;
        v.scale = 2.8;
        v.coverage = 0.78;
        v.softness = 0.22;
        v.height_fall = 0.15;
        v.rise = 1.6;
        v.curl = 0.65;
        v.shadow = 1.2;
    }
    if group.is_empty() {
        return Ok(block);
    }
    let own = look
        .values
        .iter()
        .map(|(n, v)| (n.as_str().to_owned(), v.clone()));
    let start = format!("{name}.");
    // the tracks lie in the order of their names, and a film has thousands
    let near = tracks.range(name..).take_while(|(track, _)| track.as_str().starts_with(name.as_str()));
    let moving = near.filter_map(|(track, value)| {
        let value_name = track.as_str().strip_prefix(&start)?;
        Some((value_name.to_owned(), vec![*value]))
    });
    let mut errors = Vec::new();
    let all: Vec<(String, Vec<f32>)> = own.chain(moving).collect();
    // Apply compound `soaked` first so explicit fine overrides always win over it.
    for (value, numbers) in all.iter().filter(|(k, _)| k == "soaked") {
        if let Err(mut e) = set(&mut block, group, value, numbers) {
            e.message = format!("look \"{name}\" ({}): {}", look.kind, e.message);
            errors.push(e);
        }
    }
    for (value, numbers) in all.iter().filter(|(k, _)| k != "soaked") {
        if let Err(mut e) = set(&mut block, group, value, numbers) {
            e.message = format!("look \"{name}\" ({}): {}", look.kind, e.message);
            errors.push(e);
        }
    }
    let (far, spot) = (
        if group == "rim" {
            block.own.rim
        } else {
            block.own.key
        },
        block.own.spot,
    );
    let nowhere = match group {
        "key" | "rim" => (far.direction == [0.0; 3]).then_some("direction"),
        "moon" => (block.own.moon.way == [0.0; 3]).then_some("way"),
        "sky" => (block.own.sky.glow_way == [0.0; 3]).then_some("glow_way"),
        "spot" => (spot.place == spot.target).then_some("target"),
        _ => None,
    };
    if let Some(value) = nowhere {
        errors.push(refused(
            "look.no_direction",
            format!(
                "look \"{name}\" ({}): \"{value}\" points nowhere",
                look.kind
            ),
            "give a way or a place that leads somewhere, such as [-0.5, -0.6, 0.62]".into(),
        ));
    }
    Error::all(errors).map_or(Ok(block), Err)
}

/// The values of a `material.dust` at one moment, `None` for a look of another kind.
pub fn dust_of(scene: &Scene, name: &Name, state: &FrameState) -> Result<Option<Dust>, Error> {
    let look = scene.looks.get(name).filter(|look| look.kind.as_str() == DUST);
    look.map(|look| Ok(block(name, look, &state.values)?.own.dust)).transpose()
}

/// True for look kinds that belong on `Build::Volume` air objects.
pub fn is_volume_kind(kind: &str) -> bool {
    matches!(kind, "air.volume" | "air.cloud" | "air.smoke")
}

/// The values of an `air.volume`, `air.cloud` or `air.smoke` look at one moment.
pub fn volume_of(scene: &Scene, name: &Name, state: &FrameState) -> Result<Option<Volume>, Error> {
    let look = scene
        .looks
        .get(name)
        .filter(|look| is_volume_kind(look.kind.as_str()));
    look.map(|look| {
        let mut v = block(name, look, &state.values)?.own.volume;
        let track_mode = Name::new(&format!("{name}.mode"))
            .ok()
            .is_some_and(|t| state.values.contains_key(&t));
        let explicit_mode = track_mode || look.values.iter().any(|(k, _)| k.as_str() == "mode");
        if !explicit_mode {
            v.mode = match look.kind.as_str() {
                "air.cloud" => 1.0,
                "air.smoke" => 2.0,
                _ => 0.0,
            };
        }
        Ok(v)
    })
    .transpose()
}

/// One flat colour that stands for a look, and whether it shines by itself. `None` where the look does not say one: a
/// surface of the film without a value `colour`. Tracks do not count.
pub fn flat_colour(look: &Look) -> Option<([f32; 3], bool)> {
    let given = |name: &str| match look.values.iter().find(|(own, _)| own.as_str() == name)?.1[..] {
        [x, y, z] => Some([x, y, z]),
        _ => None,
    };
    let kind = look.kind.as_str();
    let known = knobs(kind);
    let value = |name: &str| {
        given(name).or_else(|| match known.iter().find(|knob| knob.name == name)?.default {
            Some(Setting::Three(colour)) => Some(colour),
            _ => None,
        })
    };
    match kind {
        "material.pane" => return Some(([1.0, 0.72, 0.38], true)),
        SCREEN => return Some(([0.62, 0.78, 1.0], true)),
        "material.water" => return Some(([0.02, 0.05, 0.07], false)),
        // the hits bring the colours of the file
        rendom_scene::OWN_COLOURS => return Some((value("tint")?, false)),
        _ => {}
    }
    if let (Some(light), Some(dark)) = (value("colour_light"), value("colour_dark")) {
        return Some((std::array::from_fn(|i| 0.5 * (light[i] + dark[i])), false));
    }
    let glow = given("glow").filter(|glow| glow.iter().any(|share| *share > 0.0));
    if let Some(glow) = glow {
        let most = glow.iter().copied().fold(0.0, f32::max);
        return Some((glow.map(|share| share / most), true));
    }
    Some((value("colour")?, false))
}

/// Everything that is wrong with the looks of a scene.
pub fn check(scene: &Scene) -> Vec<Error> {
    let mut errors = Vec::new();
    let mut once: BTreeMap<&str, &Name> = BTreeMap::new();
    for (name, look) in &scene.looks {
        match block(name, look, &BTreeMap::new()) {
            Err(e) => errors.push(e),
            // each value a track of this look will give, one after the other; a film has thousands of others
            Ok(_) => {
                let near = scene.tracks.range(name..);
                let near = near.take_while(|(track, _)| track.as_str().starts_with(name.as_str()));
                let own = near.filter(|(track, _)| track.as_str()[name.as_str().len()..].starts_with('.'));
                errors.extend(own.filter_map(|(track, keys)| {
                    let one = |v: f32| block(name, look, &BTreeMap::from([(track.clone(), v)])).err();
                    keys.keys.iter().find_map(|key| one(key.value))
                }));
            }
        }
        errors.extend(crate::aim::check(scene, name, look));
        let kind = look.kind.as_str();
        let film = kind == "material.film";
        if film != look.surface.is_some() {
            errors.push(refused(
                "look.surface",
                if film {
                    format!("look \"{name}\" is a material.film without a shader")
                } else {
                    format!("look \"{name}\" is a {kind} and names a shader")
                },
                "a look with \"surface\": \"file.slang\" has the kind material.film, and no other"
                    .into(),
            ));
        }
        if film && look.bands().is_none() && look.values.iter().any(|value| value.0.as_str() == BANDS) {
            errors.push(refused(
                "look.wrong_form",
                format!("look \"{name}\": \"{BANDS}\" is a list of colours from shadow to light"),
                "write them as [[0.1, 0.1, 0.2], [0.8, 0.7, 0.5]]; a fourth number is the light at which a colour begins".into(),
            ));
        }
        if (kind == SCREEN) == look.picture.is_empty() {
            errors.push(if kind == SCREEN {
                refused(
                    "look.no_picture",
                    format!("look \"{name}\" is a {kind} and names no picture"),
                    "rendom screen THING FILE puts a picture or a video on a thing; in the text it is \"picture\": {\"source\": \"pictures/still.png\"}".into(),
                )
            } else {
                refused(
                    "look.picture",
                    format!("look \"{name}\" is a {kind} and names a picture"),
                    format!("give it the kind {SCREEN}, or take \"picture\" out"),
                )
            });
        }
        for picture in look.picture.iter().filter(|p| !(0.0..=100.0).contains(&p.speed)) {
            errors.push(refused(
                "look.outside_range",
                format!("look \"{name}\": the speed {} of its picture is not between 0 and 100", picture.speed),
                "1 is the rate of the source, 0 holds its first frame".into(),
            ));
        }
        let single = [
            "light.key",
            "light.rim",
            "light.sky",
            "light.moon",
            "air.fog",
            "picture.finish",
        ];
        let family = if crate::look::is_fog(kind) { "air.fog" } else { kind };
        if single.contains(&family)
            && let Some(other) = once.insert(family, name)
        {
            errors.push(refused(
                "look.twice",
                format!("\"{other}\" and \"{name}\" are both {kind}"),
                "keep one of them; tracks can change its values during the film".into(),
            ));
        }
    }
    let things = scene.objects.iter().chain(scene.model_objects());
    for (object, name) in things.flat_map(|object| object.looks().map(move |look| (object, look))) {
        if let Some(look) = scene.looks.get(name) {
            if object.is_volume() {
                if !is_volume_kind(look.kind.as_str()) {
                    errors.push(refused(
                        "look.no_air",
                        format!(
                            "air volume \"{}\" uses \"{}\", which is a {}",
                            object.name, name, look.kind
                        ),
                        "give an air volume a look of kind air.volume, air.cloud or air.smoke".into(),
                    ));
                }
            } else if !look.kind.as_str().starts_with("material.") {
                errors.push(refused(
                    "look.no_material",
                    format!(
                        "\"{}\" is made of \"{}\", which is a {}",
                        object.name, name, look.kind
                    ),
                    "give the object a look whose kind begins with material.".into(),
                ));
            }
        }
    }
    errors
}

/// Authored tracks with a qualified name outside the scene's known targets.
pub fn authored_track_warnings(scene: &Scene) -> Vec<Error> {
    // Film shaders can give their own meanings to channels.
    let custom = scene.film.distance.is_some()
        || scene.film.light.is_some()
        || scene.film.air.is_some()
        || scene.film.picture_file().is_some()
        || !scene.film.operators.is_empty()
        || !scene.film.shapes.is_empty()
        || scene.looks.values().any(|look| look.surface.is_some());
    if custom {
        return Vec::new();
    }
    let known: Vec<_> = scene.looks.keys().map(Name::as_str)
        .chain(scene.objects.iter().chain(scene.model_objects()).map(|object| object.name.as_str()))
        .collect();
    scene.tracks.keys().filter_map(|track| {
        let (owner, field) = track.as_str().split_once('.')?;
        if matches!(owner, "picture" | "film" | "wind")
            || known.iter().any(|name| track.as_str().strip_prefix(name).is_some_and(|rest| rest.starts_with('.')))
        {
            return None;
        }
        let mut near = known.clone();
        near.sort_by_key(|name| (edit_distance(name, owner), *name));
        let next = if near.is_empty() {
            "name a look or thing in the scene".into()
        } else {
            format!("nearest names: {}", near.into_iter().take(4).collect::<Vec<_>>().join(", "))
        };
        Some(Error::new(
            Failure::NotFound,
            "look.unknown",
            format!("track {track} names no look or thing {owner:?} for field {field:?}"),
            next,
        ))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_rim_defaults_screen_light_to_zero() {
        let rim = Own::default().rim;
        assert_eq!(rim.screen_light, 0.0);
        let rim_knobs = knobs("light.rim");
        assert!(rim_knobs.iter().any(|k| k.name == "screen_light"));
        let name = Name::new("rim_light").unwrap();
        let make_look = |values: BTreeMap<Name, Vec<f32>>| Look {
            kind: Name::new("light.rim").unwrap(),
            surface: None,
            lights: None,
            behind: None,
            picture: Vec::new(),
            light_mode: None,
            values,
        };
        let default_block = block(&name, &make_look(BTreeMap::new()), &BTreeMap::new()).unwrap();
        assert_eq!(default_block.own.rim.screen_light, 0.0);

        let mut values = BTreeMap::new();
        values.insert(Name::new("screen_light").unwrap(), vec![0.75]);
        let scaled_block = block(&name, &make_look(values.clone()), &BTreeMap::new()).unwrap();
        assert_eq!(scaled_block.own.rim.screen_light, 0.75);

        values.insert(Name::new("screen_light").unwrap(), vec![1.5]);
        assert!(block(&name, &make_look(values), &BTreeMap::new()).is_err());
    }
}
