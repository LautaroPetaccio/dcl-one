#define_import_path boimp::fragment

#import bevy_pbr::{
    pbr_types::PbrInput,
    view_transformations::{direction_view_to_world, position_view_to_world, position_world_to_clip}
}

#import boimp::shared::{ImposterVertexOut, unpack_pbrinput, weighted_props};
#import boimp::bindings::{imposter_data, sample_positions_from_camera_dir, sample_uvs_unbounded, sample_tile, sample_tile_material};

// the imposter's surface at this fragment: ready to light, and where the baked surface stands
// in the world (the pbr input's own world position is the render mesh's, where the fragment is
// drawn), for the depth an effect reads
struct ImposterSurface {
    pbr_input: PbrInput,
    world_position: vec3<f32>,
}

// the imposter's surface at this fragment, ready to light: discards where the imposter is
// transparent or hidden. an extension's fragment shader can call it in place of boimp's own
// fragment shader, and light the result its own way.
fn imposter_pbr_input(in: ImposterVertexOut) -> PbrInput {
    return imposter_surface(in).pbr_input;
}

// as `imposter_pbr_input`, with where the baked surface stands
fn imposter_surface(in: ImposterVertexOut) -> ImposterSurface {
    let inv_rot = mat3x3(
        in.inverse_rotation_0c,
        in.inverse_rotation_1c,
        in.inverse_rotation_2c,
    );

    let camera_world_position = position_view_to_world(vec3<f32>(0.0));
#ifdef VIEW_PROJECTION_ORTHOGRAPHIC
    let back_vec = direction_view_to_world(vec3<f32>(0.0, 0.0, 1.0));
#else
    let back_vec = camera_world_position - in.world_position;
#endif

    // For looking-up views past horizontal, snap to the closest in-grid
    // angle (the horizon ring). The grid has no tile coverage above
    // horizontal in hemispherical mode, so without this the closest-3
    // tiles selection swings to whatever's nearest in uv and the
    // imposter jumps; clamping freezes it at its horizontal appearance.
    // Only applies in hemispherical mode — spherical covers all
    // directions and horizontal mode is a 1D ring around the equator.
#ifdef GRID_HEMISPHERICAL
    let back = normalize(vec3<f32>(back_vec.x, max(back_vec.y, 0.0), back_vec.z));
#else
    let back = normalize(back_vec);
#endif

    let samples = sample_positions_from_camera_dir(back * inv_rot);

    let uv_a = sample_uvs_unbounded(in.base_world_position, in.world_position, inv_rot, samples.tile_indices[0], in.content_half_extent);
    let uv_b = sample_uvs_unbounded(in.base_world_position, in.world_position, inv_rot, samples.tile_indices[1], in.content_half_extent);

    let props_a = sample_tile_material(uv_a, samples.tile_indices[0], vec2(0.0));
    let props_b = sample_tile_material(uv_b, samples.tile_indices[1], vec2(0.0));

#ifndef GRID_HORIZONTAL
    let uv_c = sample_uvs_unbounded(in.base_world_position, in.world_position, inv_rot, samples.tile_indices[2], in.content_half_extent);
    let props_c = sample_tile_material(uv_c, samples.tile_indices[2], vec2(0.0));
#endif

    let weights = samples.tile_weights;
    let props_ab = weighted_props(props_a, props_b, weights.x / max(weights.x + weights.y, 0.0001));
#ifndef GRID_HORIZONTAL
    let props_final = weighted_props(props_ab, props_c, (weights.x + weights.y) / (weights.x + weights.y + weights.z));
#else 
    let props_final = props_ab;
#endif

    if props_final.rgba.a < 0.01 {
        discard;
        // out.color = vec4(0.0, 0.2, 0.0, 0.2);
        // return out;
    }

    // Reconstruct surface from imposter *center* (`base_world_position`),
    // not from the cube-face fragment position. The stored depth encodes
    // `(P - C) · T / scale`, so the center is the correct origin to add
    // the parallax offset to.
    let surface_world_position = in.base_world_position + back * props_final.depth * imposter_data.center_and_scale.w;

// we can discard based on actual depth if we have the depth prepass data
#ifdef DEPTH_PREPASS
#ifndef PREPASS_PIPELINE
    let existing_depth_ndc = bevy_pbr::prepass_utils::prepass_depth(in.position, 0u);
    let imposted_ndc = position_world_to_clip(surface_world_position);
    let imposter_depth_ndc = imposted_ndc.z / imposted_ndc.w;
    
    if imposter_depth_ndc < existing_depth_ndc {
        // out.color = vec4<f32>(0.0, 0.5, 0.0, 0.5);
        // return out;
        discard;
    }
#endif
#endif

    var pbr_input = unpack_pbrinput(props_final, in.position);    
    pbr_input.N = inv_rot * normalize(pbr_input.N);
    pbr_input.world_normal = pbr_input.N;

    pbr_input.material.base_color.a *= imposter_data.alpha;

    return ImposterSurface(pbr_input, surface_world_position);
}
