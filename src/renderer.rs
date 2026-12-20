use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use wgpu::util::DeviceExt;

use crate::atlas::{Camera, Coloring, Embedding, PlotStyle, Rotation};
use crate::storage::GlassError;
use crate::theme::Palette;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Uniforms {
    pub camera: [f32; 4],
    pub paint: [f32; 4],
    pub options: [f32; 4],
    pub background: [f32; 4],
    pub mode: [f32; 4],
    pub viewport: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RotationUniform {
    pub origin: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub front: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ScreenUniform {
    pub dimensions: [u32; 4],
    pub origin: [i32; 2],
    pub view_size: [i32; 2],
    pub shift: [f32; 2],
    pub base: [f32; 2],
}

#[derive(Clone)]
pub struct SceneData {
    pub slot: usize, // 0 = main, 1 = compare, 2 = linked gene panel
    pub map: Embedding,
    pub color: Coloring,
    pub mask: Option<std::sync::Arc<Vec<u8>>>,
    pub mask_id: u64,
    pub focus: i32,
    pub style: PlotStyle,
    pub camera: Camera,
}

impl SceneData {
    pub fn foreground(&self) -> bool {
        self.color.gene.is_some()
            && self.color.low == 0.0
            && self.color.high > 0.0
            && self.mask.is_none()
            && self.focus < 0
    }
    pub fn isolate(&self) -> bool {
        self.style.hide_others && (self.mask.is_some() || self.focus >= 0)
    }
    pub fn separate(&self) -> bool {
        self.mask.is_some() || self.focus >= 0 || self.foreground()
    }
}

#[derive(PartialEq, Eq, Clone)]
struct FrameKey {
    map_id: u64,
    color_id: u64,
    mask_id: u64,
    focus: i32,
    width: u32,
    height: u32,
    ppp_bits: u32,
    zoom_bits: u32,
    yaw_bits: u32,
    pitch_bits: u32,
    off_bits: [u32; 2],
    size_bits: u32,
    alpha_bits: u32,
    light: bool,
    scheme: i32,
    logarithmic: bool,
    individual: bool,
    hide_others: bool,
}

impl FrameKey {
    fn from(s: &SceneData, w: u32, h: u32, ppp: f32) -> Self {
        Self {
            map_id: s.map.id,
            color_id: s.color.id,
            mask_id: s.mask_id,
            focus: s.focus,
            width: w,
            height: h,
            ppp_bits: ppp.to_bits(),
            zoom_bits: s.camera.zoom.to_bits(),
            yaw_bits: s.camera.yaw.to_bits(),
            pitch_bits: s.camera.pitch.to_bits(),
            off_bits: [s.camera.offset[0].to_bits(), s.camera.offset[1].to_bits()],
            size_bits: s.style.size.to_bits(),
            alpha_bits: s.style.alpha.to_bits(),
            light: s.style.light,
            scheme: s.style.scheme,
            logarithmic: s.style.logarithmic,
            individual: s.style.individual_sprites,
            hide_others: s.style.hide_others,
        }
    }
}

#[derive(PartialEq, Clone)]
struct GridKey {
    map_id: u64,
    mask_id: u64,
    priority_id: u64,
    focus: i32,
    isolate: bool,
    size: [i32; 2],
    scale_bits: u32,
    center_bits: [u32; 2],
    phase_bits: [u32; 2],
}

struct SlotCache {
    xy_id: u64,
    val_id: u64,
    mask_id: u64,
    palette_key: String,
    xy_buf: Option<wgpu::Buffer>,
    morton_id: u64,
    morton_xy_buf: Option<wgpu::Buffer>,
    morton_orig_buf: Option<wgpu::Buffer>,
    z_buf: Option<wgpu::Buffer>,
    val_buf: Option<wgpu::Buffer>,
    mask_buf: Option<wgpu::Buffer>,
    palette_buf: Option<wgpu::Buffer>,
    depth_tex: Option<(u32, u32, wgpu::TextureView)>,
    color_tex: Option<(u32, u32, wgpu::Texture, wgpu::TextureView, egui::TextureId)>,
    last_frame: Option<FrameKey>,
    bins_buf: Option<(usize, wgpu::Buffer)>,
    grid_key: Option<GridKey>,
    grid_base: [f32; 2],
    uniform_buf: wgpu::Buffer,
    uniform_buf2: wgpu::Buffer,
    rot_buf: wgpu::Buffer,
    screen_buf: wgpu::Buffer,
}

struct PreparedDraw {
    use_grid: bool,
    is_3d: bool,
    cells: u32,
    bg: wgpu::Color,
    bg_draw_1: wgpu::BindGroup,
    bg_draw_2: Option<wgpu::BindGroup>,
    bg_shade: Option<wgpu::BindGroup>,
}

pub struct CellGpuState {
    pipeline_2d: wgpu::RenderPipeline,
    pipeline_3d: wgpu::RenderPipeline,
    pipeline_place: wgpu::ComputePipeline,
    pipeline_shade: wgpu::RenderPipeline,
    bgl_draw: wgpu::BindGroupLayout,
    bgl_place: wgpu::BindGroupLayout,
    bgl_shade: wgpu::BindGroupLayout,
    empty_buf: wgpu::Buffer,
    pub format: wgpu::TextureFormat,
    slots: Mutex<HashMap<usize, SlotCache>>,
    last_grid_reused: Mutex<bool>,
    last_used_grid: Mutex<bool>,
}

/// Fast O(N) counting-sort permutation by 12-bit (64×64) 2D Morton code.
/// Preserves exact original indices for `val_buf`, `mask_buf`, and `shade_cells` lookups.
fn build_morton_buffers(map: &Embedding) -> (Vec<f32>, Vec<u32>) {
    const BUCKETS: usize = 4096;
    let n = map.cells();
    let b = map.bounds;
    let sx = 63.0 / b.width();
    let sy = 63.0 / b.height();
    let src = &map.xy;

    let morton_of = |i: usize| -> usize {
        let x = src[i * 2];
        let y = src[i * 2 + 1];
        if !x.is_finite() || !y.is_finite() {
            return BUCKETS - 1;
        }
        let mut mx = ((x - b.x0) * sx).clamp(0.0, 63.0) as u32;
        mx = (mx | (mx << 4)) & 0x0f0f;
        mx = (mx | (mx << 2)) & 0x3333;
        mx = (mx | (mx << 1)) & 0x5555;
        let mut my = ((y - b.y0) * sy).clamp(0.0, 63.0) as u32;
        my = (my | (my << 4)) & 0x0f0f;
        my = (my | (my << 2)) & 0x3333;
        my = (my | (my << 1)) & 0x5555;
        (mx | (my << 1)) as usize
    };

    let mut counts = vec![0usize; BUCKETS];
    let mut codes = vec![0u16; n];
    for (i, code) in codes.iter_mut().enumerate() {
        let c = morton_of(i);
        *code = c as u16;
        counts[c] += 1;
    }
    let mut offsets = vec![0usize; BUCKETS];
    let mut acc = 0usize;
    for k in 0..BUCKETS {
        offsets[k] = acc;
        acc += counts[k];
    }
    let mut out_xy = vec![0.0f32; n * 2];
    let mut out_orig = vec![0u32; n];
    for i in 0..n {
        let slot = offsets[codes[i] as usize];
        offsets[codes[i] as usize] = slot + 1;
        out_xy[slot * 2] = src[i * 2];
        out_xy[slot * 2 + 1] = src[i * 2 + 1];
        out_orig[slot] = i as u32;
    }
    (out_xy, out_orig)
}

impl CellGpuState {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cellglass_shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let ro_storage = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_draw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cellglass_draw_bgl"),
            entries: &[
                ro_storage(0, wgpu::ShaderStages::VERTEX),
                ro_storage(1, wgpu::ShaderStages::VERTEX),
                ro_storage(2, wgpu::ShaderStages::VERTEX),
                uniform(3, wgpu::ShaderStages::VERTEX),
                ro_storage(4, wgpu::ShaderStages::VERTEX),
                ro_storage(5, wgpu::ShaderStages::VERTEX),
                uniform(6, wgpu::ShaderStages::VERTEX),
            ],
        });

        let bgl_place = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cellglass_place_bgl"),
            entries: &[
                ro_storage(0, wgpu::ShaderStages::COMPUTE),
                ro_storage(1, wgpu::ShaderStages::COMPUTE),
                ro_storage(2, wgpu::ShaderStages::COMPUTE),
                uniform(3, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform(5, wgpu::ShaderStages::COMPUTE),
                ro_storage(6, wgpu::ShaderStages::COMPUTE),
            ],
        });

        let bgl_shade = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cellglass_shade_bgl"),
            entries: &[
                ro_storage(0, wgpu::ShaderStages::FRAGMENT),
                ro_storage(1, wgpu::ShaderStages::FRAGMENT),
                uniform(2, wgpu::ShaderStages::FRAGMENT),
                uniform(3, wgpu::ShaderStages::FRAGMENT),
                ro_storage(4, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let pl_draw = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cellglass_draw_pl"),
            bind_group_layouts: &[Some(&bgl_draw)],
            immediate_size: 0,
        });

        let blend = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        let pipeline_2d = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cellglass_2d"),
            layout: Some(&pl_draw),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("cell_vertex_2d"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("cell_fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pipeline_3d = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cellglass_3d"),
            layout: Some(&pl_draw),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("cell_vertex_3d"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("spatial_fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pl_place = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cellglass_place_pl"),
            bind_group_layouts: &[Some(&bgl_place)],
            immediate_size: 0,
        });
        let pipeline_place = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cellglass_place"),
            layout: Some(&pl_place),
            module: &shader,
            entry_point: Some("place_cells"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pl_shade = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cellglass_shade_pl"),
            bind_group_layouts: &[Some(&bgl_shade)],
            immediate_size: 0,
        });
        let pipeline_shade = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cellglass_shade"),
            layout: Some(&pl_shade),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("cover_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("shade_cells"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let empty_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cellglass_empty"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            pipeline_2d,
            pipeline_3d,
            pipeline_place,
            pipeline_shade,
            bgl_draw,
            bgl_place,
            bgl_shade,
            empty_buf,
            format: target_format,
            slots: Mutex::new(HashMap::new()),
            last_grid_reused: Mutex::new(false),
            last_used_grid: Mutex::new(false),
        }
    }

    pub fn last_grid_stats(&self) -> (bool, bool) {
        (*self.last_used_grid.lock().unwrap(), *self.last_grid_reused.lock().unwrap())
    }

    /// Render directly to a persistent offscreen texture, optionally recording hardware GPU timestamps.
    pub fn render_bench_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        width: u32,
        height: u32,
        scale: f32,
    ) -> (bool, bool) {
        self.render_bench_frame_ts(device, queue, scene, width, height, scale, None).0
    }

    pub fn render_bench_frame_ts(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        width: u32,
        height: u32,
        scale: f32,
        ts: Option<(&wgpu::QuerySet, &wgpu::Buffer, &wgpu::Buffer)>,
    ) -> ((bool, bool), Option<f64>) {
        let w = width.max(8);
        let h = height.max(8);
        let tex_view = {
            let mut slots = self.slots.lock().unwrap();
            let cache = slots.entry(scene.slot).or_insert_with(|| SlotCache {
                xy_id: 0,
                val_id: 0,
                mask_id: 0,
                palette_key: String::new(),
                xy_buf: None,
                morton_id: 0,
                morton_xy_buf: None,
                morton_orig_buf: None,
                z_buf: None,
                val_buf: None,
                mask_buf: None,
                palette_buf: None,
                depth_tex: None,
                color_tex: None,
                last_frame: None,
                bins_buf: None,
                grid_key: None,
                grid_base: [0.0, 0.0],
                uniform_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_u1"),
                    contents: bytemuck::bytes_of(&Uniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
                uniform_buf2: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_u2"),
                    contents: bytemuck::bytes_of(&Uniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
                rot_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_rot"),
                    contents: bytemuck::bytes_of(&RotationUniform::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
                screen_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_screen"),
                    contents: bytemuck::bytes_of(&ScreenUniform::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
            });
            if cache.color_tex.as_ref().map(|(tw, th, _, _, _)| (*tw, *th)) != Some((w, h)) {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("cellglass_bench_target"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = tex.create_view(&Default::default());
                cache.color_tex = Some((w, h, tex, view, egui::TextureId::default()));
            }
            cache.color_tex.as_ref().unwrap().3.clone()
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cellglass_bench_enc"),
        });
        if let Some((qs, _, _)) = ts {
            encoder.write_timestamp(qs, 0);
        }
        let draw = self.upload_slot(device, queue, &mut encoder, scene, w, h, scale);
        let depth_view = if draw.is_3d {
            Some(self.ensure_depth(device, scene.slot, w, h))
        } else {
            None
        };
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cellglass_bench_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &tex_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(draw.bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|dv| wgpu::RenderPassDepthStencilAttachment {
                    view: dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if draw.use_grid {
                rp.set_pipeline(&self.pipeline_shade);
                rp.set_bind_group(0, draw.bg_shade.as_ref().unwrap(), &[]);
                rp.draw(0..3, 0..1);
            } else {
                rp.set_pipeline(if draw.is_3d { &self.pipeline_3d } else { &self.pipeline_2d });
                rp.set_bind_group(0, &draw.bg_draw_1, &[]);
                rp.draw(0..6, 0..draw.cells);
                if let Some(ref bg2) = draw.bg_draw_2 {
                    rp.set_bind_group(0, bg2, &[]);
                    rp.draw(0..6, 0..draw.cells);
                }
            }
        }
        if let Some((qs, resolve_buf, read_buf)) = ts {
            encoder.write_timestamp(qs, 1);
            encoder.resolve_query_set(qs, 0..2, resolve_buf, 0);
            encoder.copy_buffer_to_buffer(resolve_buf, 0, read_buf, 0, 16);
        }
        queue.submit(std::iter::once(encoder.finish()));
        let gpu_ms = if let Some((_, _, read_buf)) = ts {
            let slice = read_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            if rx.recv().ok().and_then(|r| r.ok()).is_some() {
                let elapsed = match slice.get_mapped_range() {
                    Ok(data) => {
                        let t0 = u64::from_le_bytes(data[0..8].try_into().unwrap());
                        let t1 = u64::from_le_bytes(data[8..16].try_into().unwrap());
                        let period = queue.get_timestamp_period() as f64;
                        Some((t1.saturating_sub(t0) as f64) * period / 1_000_000.0)
                    }
                    Err(_) => None,
                };
                read_buf.unmap();
                elapsed
            } else {
                None
            }
        } else {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            None
        };
        (self.last_grid_stats(), gpu_ms)
    }

    /// Render to an offscreen target and return `(used_grid, reused_grid, raw_pixels)` for pixel-exact cache tests.
    pub fn render_to_bytes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        width: u32,
        height: u32,
        scale: f32,
    ) -> (bool, bool, Vec<u8>) {
        let w = width.max(8);
        let h = height.max(8);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cellglass_verify_tex"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cellglass_verify_enc"),
        });
        let draw = self.upload_slot(device, queue, &mut encoder, scene, w, h, scale);
        let depth_view = if draw.is_3d {
            Some(self.ensure_depth(device, scene.slot, w, h))
        } else {
            None
        };
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cellglass_verify_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(draw.bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|dv| wgpu::RenderPassDepthStencilAttachment {
                    view: dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if draw.use_grid {
                rp.set_pipeline(&self.pipeline_shade);
                rp.set_bind_group(0, draw.bg_shade.as_ref().unwrap(), &[]);
                rp.draw(0..3, 0..1);
            } else {
                rp.set_pipeline(if draw.is_3d { &self.pipeline_3d } else { &self.pipeline_2d });
                rp.set_bind_group(0, &draw.bg_draw_1, &[]);
                rp.draw(0..6, 0..draw.cells);
                if let Some(ref bg2) = draw.bg_draw_2 {
                    rp.set_bind_group(0, bg2, &[]);
                    rp.draw(0..6, 0..draw.cells);
                }
            }
        }
        let bpr = (w * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cellglass_verify_rb"),
            size: (bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().expect("GPU verification readback range failed");
        let mut out = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            out[y * (w * 4) as usize..(y + 1) * (w * 4) as usize]
                .copy_from_slice(&mapped[y * bpr as usize..y * bpr as usize + (w * 4) as usize]);
        }
        drop(mapped);
        readback.unmap();
        let (used, reused) = self.last_grid_stats();
        (used, reused, out)
    }

    fn upload_slot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneData,
        width: u32,
        height: u32,
        ppp: f32,
    ) -> PreparedDraw {
        let mut slots = self.slots.lock().unwrap();
        let cache = slots.entry(scene.slot).or_insert_with(|| SlotCache {
            xy_id: 0,
            val_id: 0,
            mask_id: 0,
            palette_key: String::new(),
            xy_buf: None,
            morton_id: 0,
            morton_xy_buf: None,
            morton_orig_buf: None,
            z_buf: None,
            val_buf: None,
            mask_buf: None,
            palette_buf: None,
            depth_tex: None,
            color_tex: None,
            last_frame: None,
            bins_buf: None,
            grid_key: None,
            grid_base: [0.0, 0.0],
            uniform_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_u1"),
                contents: bytemuck::bytes_of(&Uniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            uniform_buf2: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_u2"),
                contents: bytemuck::bytes_of(&Uniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            rot_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_rot"),
                contents: bytemuck::bytes_of(&RotationUniform::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            screen_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_screen"),
                contents: bytemuck::bytes_of(&ScreenUniform::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        });

        if cache.xy_id != scene.map.id {
            cache.xy_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_xy"),
                contents: bytemuck::cast_slice(&scene.map.xy),
                usage: wgpu::BufferUsages::STORAGE,
            }));
            cache.z_buf = scene.map.depth.as_ref().map(|d| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_z"),
                    contents: bytemuck::cast_slice(&d.values),
                    usage: wgpu::BufferUsages::STORAGE,
                })
            });
            cache.xy_id = scene.map.id;
        }
        if cache.val_id != scene.color.id {
            cache.val_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_val"),
                contents: bytemuck::cast_slice(&scene.color.values),
                usage: wgpu::BufferUsages::STORAGE,
            }));
            cache.val_id = scene.color.id;
        }
        if let Some(ref m) = scene.mask {
            if cache.mask_id != scene.mask_id {
                let pad = (4 - (m.len() % 4)) % 4;
                let mut padded = Vec::with_capacity(m.len() + pad);
                padded.extend_from_slice(m);
                padded.resize(m.len() + pad, 0);
                cache.mask_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_mask"),
                    contents: &padded,
                    usage: wgpu::BufferUsages::STORAGE,
                }));
                cache.mask_id = scene.mask_id;
            }
        } else {
            cache.mask_buf = None;
            cache.mask_id = 0;
        }

        let pkey = format!("{}-{}-{}", scene.style.light, scene.style.scheme, scene.color.groups.len());
        if cache.palette_key != pkey {
            let pal: Vec<[f32; 4]> = if scene.color.is_categorical() {
                scene.color.groups.iter().map(|g| Palette::group(g.id, scene.style.light).as_array()).collect()
            } else {
                Palette::gradient(scene.style.light, scene.style.scheme).into_iter().map(|c| c.as_array()).collect()
            };
            cache.palette_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cellglass_palette"),
                contents: bytemuck::cast_slice(&pal),
                usage: wgpu::BufferUsages::STORAGE,
            }));
            cache.palette_key = pkey;
        }

        let bg_arr = scene.style.background().as_array();
        let bg_clear = wgpu::Color {
            r: bg_arr[0] as f64,
            g: bg_arr[1] as f64,
            b: bg_arr[2] as f64,
            a: 1.0,
        };
        let n = scene.map.cells();
        let diameter = scene.style.diameter(n, scene.camera.zoom) * ppp;
        let is_3d = scene.map.depth.is_some();
        let use_grid = !is_3d && n >= 750_000 && !scene.style.individual_sprites && diameter <= 6.0 && width > 8 && height > 8;

        let xy_ref = cache.xy_buf.as_ref().unwrap();
        let val_ref = cache.val_buf.as_ref().unwrap();
        let mask_ref = cache.mask_buf.as_ref().unwrap_or(&self.empty_buf);
        let pal_ref = cache.palette_buf.as_ref().unwrap();
        let z_ref = cache.z_buf.as_ref().unwrap_or(&self.empty_buf);

        let range = scene.color.high - scene.color.low;
        let inv_range = if range > 0.0 { 1.0 / range } else { 0.0 };
        let k = scene.camera.scale(&scene.map, width as f32, height as f32);

        if use_grid {
            // Build O(N) 2D Morton-sorted GPU xy + original index once per large map (>=750k pts).
            // Turns scattered VRAM atomicMax into L2-coherent bursts (~5x faster at 10M points).
            if cache.morton_id != scene.map.id {
                let (mxy, morig) = build_morton_buffers(&scene.map);
                cache.morton_xy_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_morton_xy"),
                    contents: bytemuck::cast_slice(&mxy),
                    usage: wgpu::BufferUsages::STORAGE,
                }));
                cache.morton_orig_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_morton_orig"),
                    contents: bytemuck::cast_slice(&morig),
                    usage: wgpu::BufferUsages::STORAGE,
                }));
                cache.morton_id = scene.map.id;
            }
            let mxy_ref = cache.morton_xy_buf.as_ref().unwrap();
            let morig_ref = cache.morton_orig_buf.as_ref().unwrap();

            let w = width as i32;
            let h = height as i32;
            let pad = 192.min(w.min(h) / 8);
            let cols = (w + 2 * pad) as usize;
            let rows = (h + 2 * pad) as usize;
            let length = cols * rows * 4;
            if cache.bins_buf.as_ref().map(|(l, _)| *l) != Some(length) {
                cache.grid_key = None;
                cache.bins_buf = Some((
                    length,
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("cellglass_bins"),
                        size: length as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                ));
            }
            let bins_ref = &cache.bins_buf.as_ref().unwrap().1;
            let pan_x = scene.camera.offset[0] * k;
            let pan_y = scene.camera.offset[1] * -k;
            let qx = (pan_x * 256.0).round() / 256.0;
            let qy = (pan_y * 256.0).round() / 256.0;
            let whole = [qx.floor(), qy.floor()];
            let phase = [qx - whole[0], qy - whole[1]];
            let center = scene.map.center();
            let priority_id = if scene.foreground() || scene.focus >= 0 { scene.color.id } else { 0 };
            let key = GridKey {
                map_id: scene.map.id,
                mask_id: scene.mask_id,
                priority_id,
                focus: scene.focus,
                isolate: scene.isolate(),
                size: [w, h],
                scale_bits: k.to_bits(),
                center_bits: [center[0].to_bits(), center[1].to_bits()],
                phase_bits: [phase[0].to_bits(), phase[1].to_bits()],
            };
            let dx = whole[0] - cache.grid_base[0];
            let dy = whole[1] - cache.grid_base[1];
            let hit = cache.grid_key.as_ref() == Some(&key)
                && dx >= 0.0
                && dy >= 0.0
                && dx <= (pad * 2) as f32
                && dy <= (pad * 2) as f32;
            *self.last_used_grid.lock().unwrap() = true;
            *self.last_grid_reused.lock().unwrap() = hit;
            let origin = if hit { [dx as i32, dy as i32] } else { [pad, pad] };
            let base = if hit { cache.grid_base } else { [whole[0] - pad as f32, whole[1] - pad as f32] };

            let screen = ScreenUniform {
                dimensions: [cols as u32, rows as u32, n as u32, 0],
                origin,
                view_size: [w, h],
                shift: [width as f32 * 0.5 - phase[0], height as f32 * 0.5 - phase[1]],
                base,
            };
            let u = Uniforms {
                camera: [center[0], center[1], k, -k],
                paint: [diameter, scene.style.alpha, scene.color.low, inv_range],
                options: [
                    scene.color.groups.len() as f32,
                    scene.focus as f32,
                    if scene.mask.is_some() { 1.0 } else { 0.0 },
                    if scene.isolate() { 1.0 } else { 0.0 },
                ],
                background: bg_arr,
                mode: [
                    if scene.style.light { 1.0 } else { 0.0 },
                    if scene.foreground() { 1.0 } else { 0.0 },
                    0.0,
                    if scene.style.logarithmic { 1.0 } else { 0.0 },
                ],
                viewport: [width as f32, height as f32, 0.0, 0.0],
            };
            queue.write_buffer(&cache.screen_buf, 0, bytemuck::bytes_of(&screen));
            queue.write_buffer(&cache.uniform_buf, 0, bytemuck::bytes_of(&u));

            if !hit {
                encoder.clear_buffer(bins_ref, 0, None);
                let bg_place = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cellglass_place_bg"),
                    layout: &self.bgl_place,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: mxy_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: val_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: mask_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: cache.uniform_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: bins_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: cache.screen_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: morig_ref.as_entire_binding() },
                    ],
                });
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cellglass_place_pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.pipeline_place);
                cp.set_bind_group(0, &bg_place, &[]);
                cp.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
            }
            cache.grid_key = Some(key);
            cache.grid_base = base;

            let bg_shade = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cellglass_shade_bg"),
                layout: &self.bgl_shade,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: bins_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: val_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cache.screen_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cache.uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: pal_ref.as_entire_binding() },
                ],
            });
            let bg_dummy = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.bgl_draw,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: xy_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: val_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: mask_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cache.uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: pal_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: z_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: cache.rot_buf.as_entire_binding() },
                ],
            });
            return PreparedDraw {
                use_grid: true,
                is_3d: false,
                cells: n as u32,
                bg: bg_clear,
                bg_draw_1: bg_dummy,
                bg_draw_2: None,
                bg_shade: Some(bg_shade),
            };
        }

        // Standard instanced quad path (2D or 3D depth-tested).
        *self.last_used_grid.lock().unwrap() = false;
        *self.last_grid_reused.lock().unwrap() = false;
        cache.grid_key = None;
        if let Some(ref d) = scene.map.depth {
            let r = Rotation::new(&scene.camera, d);
            let rot_u = RotationUniform {
                origin: r.origin,
                right: r.right,
                up: r.up,
                front: r.front,
            };
            queue.write_buffer(&cache.rot_buf, 0, bytemuck::bytes_of(&rot_u));
        }

        let center = [
            scene.map.center()[0] + scene.camera.offset[0],
            scene.map.center()[1] + scene.camera.offset[1],
        ];
        let orders: &[f32] = if scene.isolate() {
            &[2.0]
        } else if scene.separate() {
            &[1.0, 2.0]
        } else {
            &[0.0]
        };

        let make_u = |order: f32| Uniforms {
            camera: [center[0], center[1], 2.0 * k / width as f32, 2.0 * k / height as f32],
            paint: [diameter, scene.style.alpha, scene.color.low, inv_range],
            options: [
                scene.color.groups.len() as f32,
                scene.focus as f32,
                if scene.mask.is_some() { 1.0 } else { 0.0 },
                if scene.isolate() { 1.0 } else { 0.0 },
            ],
            background: bg_arr,
            mode: [
                if scene.style.light { 1.0 } else { 0.0 },
                if scene.foreground() { 1.0 } else { 0.0 },
                order,
                if scene.style.logarithmic { 1.0 } else { 0.0 },
            ],
            viewport: [width as f32, height as f32, 0.0, 0.0],
        };

        queue.write_buffer(&cache.uniform_buf, 0, bytemuck::bytes_of(&make_u(orders[0])));
        let bg_draw_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cellglass_draw_bg1"),
            layout: &self.bgl_draw,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: xy_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: val_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mask_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cache.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pal_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: z_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: cache.rot_buf.as_entire_binding() },
            ],
        });

        let bg_draw_2 = if orders.len() == 2 {
            queue.write_buffer(&cache.uniform_buf2, 0, bytemuck::bytes_of(&make_u(orders[1])));
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cellglass_draw_bg2"),
                layout: &self.bgl_draw,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: xy_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: val_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: mask_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cache.uniform_buf2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: pal_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: z_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: cache.rot_buf.as_entire_binding() },
                ],
            }))
        } else {
            None
        };

        PreparedDraw {
            use_grid: false,
            is_3d,
            cells: n as u32,
            bg: bg_clear,
            bg_draw_1,
            bg_draw_2,
            bg_shade: None,
        }
    }

    fn ensure_depth(&self, device: &wgpu::Device, slot: usize, width: u32, height: u32) -> wgpu::TextureView {
        let mut slots = self.slots.lock().unwrap();
        let cache = slots.get_mut(&slot).unwrap();
        if cache.depth_tex.as_ref().map(|(w, h, _)| (*w, *h)) != Some((width, height)) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("cellglass_depth"),
                size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            cache.depth_tex = Some((width, height, tex.create_view(&Default::default())));
        }
        cache.depth_tex.as_ref().unwrap().2.clone()
    }

    /// Render any 2D, 3D, or grid-composited scene into a cached offscreen texture
    /// registered with egui. Zero GPU work is performed when the FrameKey is unchanged.
    pub fn render_to_egui(
        &self,
        render_state: &egui_wgpu::RenderState,
        scene: &SceneData,
        width: u32,
        height: u32,
        ppp: f32,
    ) -> egui::TextureId {
        let w = width.max(8);
        let h = height.max(8);
        let frame_key = FrameKey::from(scene, w, h, ppp);

        // Fast path: reuse cached texture when nothing changed!
        {
            let slots = self.slots.lock().unwrap();
            if let Some(cache) = slots.get(&scene.slot)
                && cache.last_frame.as_ref() == Some(&frame_key)
                && let Some((_, _, _, _, id)) = cache.color_tex
            {
                return id;
            }
        }

        // Ensure color target texture matches viewport pixel dimensions.
        let mut old_id_to_free = None;
        let (view, tex_id) = {
            let mut slots = self.slots.lock().unwrap();
            let cache = slots.entry(scene.slot).or_insert_with(|| SlotCache {
                xy_id: 0,
                val_id: 0,
                mask_id: 0,
                palette_key: String::new(),
                xy_buf: None,
                morton_id: 0,
                morton_xy_buf: None,
                morton_orig_buf: None,
                z_buf: None,
                val_buf: None,
                mask_buf: None,
                palette_buf: None,
                depth_tex: None,
                color_tex: None,
                last_frame: None,
                bins_buf: None,
                grid_key: None,
                grid_base: [0.0, 0.0],
                uniform_buf: render_state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_u1"),
                    contents: bytemuck::bytes_of(&Uniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
                uniform_buf2: render_state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_u2"),
                    contents: bytemuck::bytes_of(&Uniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
                rot_buf: render_state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_rot"),
                    contents: bytemuck::bytes_of(&RotationUniform::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
                screen_buf: render_state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cellglass_screen"),
                    contents: bytemuck::bytes_of(&ScreenUniform::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                }),
            });
            let needs_alloc = cache
                .color_tex
                .as_ref()
                .map(|(tw, th, _, _, _)| (*tw, *th) != (w, h))
                .unwrap_or(true);
            if needs_alloc {
                if let Some((_, _, _, _, old)) = cache.color_tex.take() {
                    old_id_to_free = Some(old);
                }
                let tex = render_state.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("cellglass_plot_color"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = tex.create_view(&Default::default());
                let id = render_state.renderer.write().register_native_texture(
                    &render_state.device,
                    &view,
                    wgpu::FilterMode::Linear,
                );
                cache.color_tex = Some((w, h, tex, view.clone(), id));
                (view, id)
            } else {
                let entry = cache.color_tex.as_ref().unwrap();
                (entry.3.clone(), entry.4)
            }
        };

        if let Some(old) = old_id_to_free {
            render_state.renderer.write().free_texture(&old);
        }

        let mut encoder = render_state.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cellglass_plot_enc"),
        });
        let draw = self.upload_slot(&render_state.device, &render_state.queue, &mut encoder, scene, w, h, ppp);
        let depth_view = if draw.is_3d {
            Some(self.ensure_depth(&render_state.device, scene.slot, w, h))
        } else {
            None
        };
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cellglass_plot_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(draw.bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|dv| wgpu::RenderPassDepthStencilAttachment {
                    view: dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if draw.use_grid {
                rp.set_pipeline(&self.pipeline_shade);
                rp.set_bind_group(0, draw.bg_shade.as_ref().unwrap(), &[]);
                rp.draw(0..3, 0..1);
            } else {
                rp.set_pipeline(if draw.is_3d { &self.pipeline_3d } else { &self.pipeline_2d });
                rp.set_bind_group(0, &draw.bg_draw_1, &[]);
                rp.draw(0..6, 0..draw.cells);
                if let Some(ref bg2) = draw.bg_draw_2 {
                    rp.set_bind_group(0, bg2, &[]);
                    rp.draw(0..6, 0..draw.cells);
                }
            }
        }
        render_state.queue.submit(std::iter::once(encoder.finish()));
        if let Some(cache) = self.slots.lock().unwrap().get_mut(&scene.slot) {
            cache.last_frame = Some(frame_key);
        }
        tex_id
    }

    /// Render the active scene offscreen directly to a PNG file (2× scale, no UI chrome).
    pub fn render_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        width: u32,
        height: u32,
        scale: f32,
        output: &Path,
    ) -> Result<(), GlassError> {
        let w = (width as f32 * scale).round().max(16.0) as u32;
        let h = (height as f32 * scale).round().max(16.0) as u32;
        let off_scene = SceneData { slot: 99, ..scene.clone() };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cellglass_export"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cellglass_export_enc"),
        });
        let draw = self.upload_slot(device, queue, &mut encoder, &off_scene, w, h, scale);
        {
            let depth_view = if draw.is_3d {
                Some(self.ensure_depth(device, 99, w, h))
            } else {
                None
            };
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cellglass_export_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(draw.bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|dv| wgpu::RenderPassDepthStencilAttachment {
                    view: dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if draw.use_grid {
                rp.set_pipeline(&self.pipeline_shade);
                rp.set_bind_group(0, draw.bg_shade.as_ref().unwrap(), &[]);
                rp.draw(0..3, 0..1);
            } else {
                rp.set_pipeline(if draw.is_3d { &self.pipeline_3d } else { &self.pipeline_2d });
                rp.set_bind_group(0, &draw.bg_draw_1, &[]);
                rp.draw(0..6, 0..draw.cells);
                if let Some(ref bg2) = draw.bg_draw_2 {
                    rp.set_bind_group(0, bg2, &[]);
                    rp.draw(0..6, 0..draw.cells);
                }
            }
        }
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cellglass_readback"),
            size: (bytes_per_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| GlassError::new(e.to_string()))?
            .map_err(|e| GlassError::new(format!("GPU readback failed: {e}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| GlassError::new(format!("GPU readback range failed: {e:?}")))?;
        let is_bgra = matches!(
            self.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let src_row = &mapped[(y * bytes_per_row) as usize..(y * bytes_per_row + w * 4) as usize];
            let dst_row = &mut rgba[(y * w * 4) as usize..((y + 1) * w * 4) as usize];
            if is_bgra {
                for x in 0..w as usize {
                    dst_row[x * 4] = src_row[x * 4 + 2];
                    dst_row[x * 4 + 1] = src_row[x * 4 + 1];
                    dst_row[x * 4 + 2] = src_row[x * 4];
                    dst_row[x * 4 + 3] = 255;
                }
            } else {
                dst_row.copy_from_slice(src_row);
                for x in 0..w as usize {
                    dst_row[x * 4 + 3] = 255;
                }
            }
        }
        drop(mapped);
        readback.unmap();
        let img = image::RgbaImage::from_raw(w, h, rgba)
            .ok_or_else(|| GlassError::new("Failed to build PNG image."))?;
        img.save(output).map_err(|e| GlassError::new(format!("Couldn't save PNG: {e}")))?;
        Ok(())
    }
}
