use super::studio::{Studio, turning_light_dir, use_cpu};
use super::*;
use rendom_mesh::Skeleton;
use rendom_output::{VideoConfig, VideoEncoder};

const TURN_SAMPLES: u32 = 8;

pub(super) const COMMAND: Command = Command {
    path: &["model", "turn"],
    topic: "rounds",
    summary: "Sweep grazing light over the reference and candidate together.",
    usage: "rendom model turn HEAVY.glb LIGHT.glb [--clip NAME] [--cpu] [--out NEW_FOLDER] [--json]",
    args: &[
        super::JSON_ARG,
        INPUT,
        OUT,
        CPU_ARG,
        Arg {
            name: "<light>",
            value: "",
            required: true,
            unit: "path",
            default: "none",
            about: "Candidate GLB in the same coordinates.",
        },
        Arg {
            name: "--clip",
            value: "NAME",
            required: false,
            unit: "GLB animation",
            default: "first shared clip",
            about: "Shared animation to sample for three paired poses on two rigged meshes.",
        },
    ],
    example: Example {
        command: "rendom model turn meshes/stone.glb meshes/stone.glb --cpu --out turning",
        needs_gpu: false,
        expect: "An eight-position light strip, short clip, and maximum sampled luminance difference.",
    },
    errors: ERRORS,
    next: "Check the candidate GLB after viewing the light sweep.",
    needs_gpu: false,
    run: Action::TextOrJson(run),
};

type Frame = [Vec<[u8; 3]>; 2];

fn run(rest: &[String], json: bool) -> Output {
    answer(&COMMAND, rest, json, |words| {
        let mut studio = Studio::new();
        execute(words, None, &mut studio)
    })
}

fn skeleton_clip(
    words: &Words,
    a: &Skeleton,
    b: &Skeleton,
) -> Result<Option<(usize, usize)>, Error> {
    let index = if let Some(name) = words.get("--clip") {
        a.clip_index(name)
    } else {
        a.clips
            .iter()
            .position(|clip| b.clip_index(&clip.name).is_some())
    };
    let pair = index.and_then(|i| b.clip_index(&a.clips[i].name).map(|j| (i, j)));
    if pair.is_none() && words.has("--clip") {
        return Err(words.wrong("both meshes must have the named animation clip"));
    }
    Ok(pair)
}

fn posed(mesh: &Mesh, clip: Option<usize>, fraction: f32) -> Mesh {
    let mut posed = mesh.clone();
    if let Some(skeleton) = posed.skeleton.take() {
        let time = clip.map_or(0.0, |i| fraction * skeleton.clips[i].duration);
        let skin = skeleton.skin(&skeleton.pose_at(clip, time));
        posed.bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
        for ((corner, place), normal) in posed.corners.iter_mut().zip(skin.places).zip(skin.normals)
        {
            corner.place = place;
            corner.normal = normal;
            for (i, p) in place.into_iter().enumerate() {
                posed.bounds[0][i] = posed.bounds[0][i].min(p);
                posed.bounds[1][i] = posed.bounds[1][i].max(p);
            }
        }
    }
    posed
}

fn pixel_luminance(rgb: [u8; 3]) -> f32 {
    (0.2126 * f32::from(rgb[0]) + 0.7152 * f32::from(rgb[1]) + 0.0722 * f32::from(rgb[2])) / 255.0
}

fn max_luma_diff(a: &[[u8; 3]], b: &[[u8; 3]]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&p, &q)| (pixel_luminance(p) - pixel_luminance(q)).abs())
        .fold(0.0_f32, f32::max)
}

pub(super) fn execute(
    words: &Words,
    cached: Option<&Arc<Reference>>,
    studio: &mut Studio,
) -> Answer {
    let [input, candidate] = words.exactly("heavy and light GLB paths")?;
    let source = Path::new(input);
    let candidate_path = Path::new(candidate);
    let light = Mesh::read(candidate_path)?;
    let fresh;
    let canonical_source = std::fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let heavy = if let Some(cache) = cached.filter(|r| r.source == canonical_source) {
        &cache.mesh
    } else {
        fresh = Mesh::read(source)?;
        &fresh
    };
    if heavy.triangles.is_empty()
        || light.triangles.is_empty()
        || !heavy.moments.is_empty()
        || !light.moments.is_empty()
    {
        return Err(words.wrong("give two nonempty GLBs with one mesh each"));
    }
    let clip = match (&heavy.skeleton, &light.skeleton) {
        (Some(a), Some(b)) => skeleton_clip(words, a, b)?,
        _ if words.has("--clip") => return Err(words.wrong("--clip needs two rigged GLBs")),
        _ => None,
    };

    let cpu_only = use_cpu(words);
    let bind = posed(heavy, None, 0.0);
    let light_bind = posed(&light, None, 0.0);

    let (frames, maximum) = if cpu_only || heavy.skeleton.is_some() || light.skeleton.is_some() {
        let reference = RoundReference::new(&bind)?;
        reference.turn(&bind, &light_bind)
    } else {
        let mut frames = Vec::with_capacity(8);
        let mut maximum = 0.0_f32;
        for step in 0..8 {
            let dir = turning_light_dir(step);
            let a = studio.render_grazing(source, &bind, [PANEL, PANEL], dir, TURN_SAMPLES)?;
            let b = studio.render_grazing(
                candidate_path,
                &light_bind,
                [PANEL, PANEL],
                dir,
                TURN_SAMPLES,
            )?;
            maximum = maximum.max(max_luma_diff(&a, &b));
            frames.push([a, b]);
        }
        (frames, maximum)
    };

    let mut poses = Vec::new();
    if let Some((a, b)) = clip {
        for fraction in [0.25, 0.5, 0.75] {
            let heavy_pose = posed(heavy, Some(a), fraction);
            let light_pose = posed(&light, Some(b), fraction);
            let (mut pair, difference) =
                RoundReference::new(&heavy_pose)?.turn(&heavy_pose, &light_pose);
            poses.push((fraction, pair.swap_remove(0), difference));
        }
    }

    let folder = out(words, candidate_path, "turn");
    let stage = stage(&folder)?;
    let picture = stage.path().join("sheet.png");
    let video = stage.path().join("turn.mp4");
    let mut canvas = Canvas::new(
        78 + (PANEL + 8) * 8,
        46 + 2 * PANEL + if poses.is_empty() { 0 } else { 2 * PANEL + 38 },
        [15, 20, 28],
    )?;
    draw_text(&mut canvas, 8, 28, "Heavy", 15.0, MUTED, true);
    draw_text(
        &mut canvas,
        8,
        36 + PANEL as i32,
        "Light",
        15.0,
        MUTED,
        true,
    );
    for (i, pixels) in frames.iter().enumerate() {
        let left = 78 + i as i32 * (PANEL as i32 + 8);
        draw_text(
            &mut canvas,
            left + 6,
            4,
            &format!("{} deg", i * 45),
            14.0,
            LABEL,
            false,
        );
        draw_panel(&mut canvas, left, 24, &pixels[0]);
        draw_panel(&mut canvas, left, 32 + PANEL as i32, &pixels[1]);
    }
    if let Some((a, _)) = clip {
        let name = &heavy.skeleton.as_ref().unwrap().clips[a].name;
        for (i, (time, pixels, difference)) in poses.iter().enumerate() {
            let left = 78 + i as i32 * (PANEL as i32 + 8);
            let top = 46 + 2 * PANEL as i32;
            draw_text(
                &mut canvas,
                left + 6,
                top,
                &format!("{name} {:.0}% · Δ {:.1}%", time * 100.0, difference * 100.0),
                14.0,
                LABEL,
                false,
            );
            draw_panel(&mut canvas, left, top + 23, &pixels[0]);
            draw_panel(&mut canvas, left, top + 31 + PANEL as i32, &pixels[1]);
        }
    }
    write_sheet_png(&canvas.into_image()?, &picture)?;
    encode(&video, &frames)?;
    std::fs::rename(stage.path(), &folder).map_err(|e| path_error(&folder, e))?;
    let data = json!({
        "picture": shown(&folder.join("sheet.png")),
        "clip": shown(&folder.join("turn.mp4")),
        "stop": format!("Largest shading difference {:.1}%", maximum * 100.0),
        "max_shading_difference": maximum,
        "poses": poses.iter().map(|(fraction, _, difference)| json!({"fraction": fraction, "max_shading_difference": difference})).collect::<Vec<_>>(),
    });
    Ok((
        data,
        vec![format!("rendom model check {}", quoted(candidate))],
    ))
}

fn encode(path: &Path, frames: &[Frame]) -> Result<(), Error> {
    let width = PANEL * 2 + 8;
    let height = PANEL + 28;
    let mut video = VideoEncoder::start(
        path,
        VideoConfig::h264_bt709(width, height, (8, 1)).with_expected_frames(frames.len()),
    )
    .map_err(super::super::of_output)?;
    for pixels in frames {
        let mut frame = Canvas::new(width, height, [15, 20, 28])?;
        draw_text(&mut frame, 8, 3, "Heavy", 14.0, LABEL, true);
        draw_text(&mut frame, PANEL as i32 + 16, 3, "Light", 14.0, LABEL, true);
        draw_panel(&mut frame, 0, 28, &pixels[0]);
        draw_panel(&mut frame, PANEL as i32 + 8, 28, &pixels[1]);
        video
            .write_frame(&frame.into_image()?)
            .map_err(super::super::of_output)?;
    }
    video.finish().map_err(super::super::of_output)?;
    Ok(())
}
