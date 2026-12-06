//! Render-world copies of the counters set by the particle simulation.

use std::mem::{offset_of, size_of};

use bevy::{
    ecs::system::SystemParam,
    prelude::{Entity, Query, Res},
    render::{render_resource::Buffer, sync_world::MainEntity},
};
use wgpu::CommandEncoder;

use crate::Attribute;

use super::{
    CachedDrawIndirectArgs, CachedEffect, CachedEffectMetadata, EffectCache, EffectsMeta,
    ExtractedEffect, ExtractedSpawner, GpuEffectMetadata, GpuIndirectIndex,
};

/// Query initialized effect instances after the render simulation has run.
#[derive(SystemParam)]
pub struct ParticleReadback<'w, 's> {
    meta: Res<'w, EffectsMeta>,
    cache: Res<'w, EffectCache>,
    effects: Query<'w, 's, (
        MainEntity,
        &'static ExtractedEffect,
        &'static CachedEffectMetadata,
        Option<&'static CachedDrawIndirectArgs>,
        &'static CachedEffect,
        Option<&'static ExtractedSpawner>,
    )>,
}

impl ParticleReadback<'_, '_> {
    /// Render-side views keyed by the main-world effect entity.
    pub fn effects(&self) -> impl Iterator<Item = ParticleReadbackView<'_>> + '_ {
        let metadata = self.meta.effect_metadata_buffer.buffer();
        let draws = self.meta.draw_indirect_args_buffer.buffer();
        self.effects.iter().filter_map(move |(entity, effect, meta, draw, cached, spawner)| {
            if !meta.table_id.is_valid() {
                return None;
            }
            let slab = self.cache.get_slab(&cached.slab_id)?;
            let capacity = cached.slice.len() as u32;
            let base = cached.slice.range().start as u64;
            let stride = effect.particle_layout.min_binding_size().get();
            let slots = effect.particle_layout.byte_offset(Attribute::AGE)
                .zip(effect.particle_layout.byte_offset(Attribute::LIFETIME))
                .map(|(age, lifetime)| ParticleSlotLayout {
                    capacity,
                    stride,
                    age: age as u64,
                    lifetime: lifetime as u64,
                });
            Some(ParticleReadbackView {
                entity: Entity::from_bits(entity.to_bits()),
                requested: spawner.map_or(0, |spawner| spawner.spawn_count),
                capacity,
                metadata: metadata?,
                metadata_offset: self.meta.effect_metadata_buffer.dynamic_offset(meta.table_id) as u64,
                draw: draw.filter(|draw| draw.is_valid()).and_then(|draw| {
                    Some((draws?, self.meta.draw_indirect_args_buffer.dynamic_offset(draw.row) as u64))
                }),
                indices: slab.indirect_index_buffer(),
                particles: slab.particle_buffer(),
                base,
                slots,
            })
        })
    }
}

/// Buffers backing one initialized effect, valid for the current render frame.
pub struct ParticleReadbackView<'a> {
    /// Main-world entity of the effect's render instance.
    pub entity: Entity,
    /// Spawns carried from this frame's extraction.
    pub requested: u32,
    /// Number of allocated particle slots.
    pub capacity: u32,
    metadata: &'a Buffer,
    metadata_offset: u64,
    draw: Option<(&'a Buffer, u64)>,
    indices: &'a Buffer,
    particles: &'a Buffer,
    base: u64,
    slots: Option<ParticleSlotLayout>,
}

impl ParticleReadbackView<'_> {
    /// Copies occupancy, cumulative accepted births, and indirect draw count.
    pub fn copy_counters(&self, encoder: &mut CommandEncoder, dest: &Buffer, offset: u64) {
        for (i, source) in [
            offset_of!(GpuEffectMetadata, alive_count),
            offset_of!(GpuEffectMetadata, particle_counter),
        ].into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                self.metadata, self.metadata_offset + source as u64, dest, offset + 4 * i as u64, 4,
            );
        }
        if let Some((draw, base)) = self.draw {
            // The instance count is the second word in both indirect draw formats.
            encoder.copy_buffer_to_buffer(draw, base + 4, dest, offset + 8, 4);
        } else {
            encoder.clear_buffer(dest, offset + 8, Some(4));
        }
    }

    /// Layout of optional slot samples for an emitter with age and lifetime attributes.
    pub fn slot_layout(&self) -> Option<ParticleSlotLayout> {
        self.slots
    }

    /// Copies the live-slot indirection and particle state for a diagnostic sample.
    pub fn copy_slots(&self, encoder: &mut CommandEncoder, dest: &Buffer, offset: u64) {
        let Some(layout) = self.slots else { return };
        let index_stride = size_of::<GpuIndirectIndex>() as u64;
        let index_len = layout.index_bytes();
        encoder.copy_buffer_to_buffer(
            self.metadata, self.metadata_offset + offset_of!(GpuEffectMetadata, indirect_write_index) as u64,
            dest, offset, 4,
        );
        encoder.copy_buffer_to_buffer(self.indices, self.base * index_stride, dest, offset + 4, index_len);
        encoder.copy_buffer_to_buffer(
            self.particles, self.base * layout.stride, dest, offset + 4 + index_len,
            layout.stride * u64::from(layout.capacity),
        );
    }
}

/// Values read from the GPU after the simulation and indirect draw preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParticleCounters {
    /// Number of living particles, regardless of visibility.
    pub alive: u32,
    /// Wrapping cumulative count of particles allocated by the GPU.
    pub accepted: u32,
    /// Number of instances in the indirect draw.
    pub drawn: u32,
}

impl ParticleCounters {
    /// Number of bytes written by [ParticleReadbackView::copy_counters].
    pub const BYTE_LEN: u64 = 12;

    /// Decodes a mapped counter row.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        Some(Self { alive: word(bytes, 0)?, accepted: word(bytes, 4)?, drawn: word(bytes, 8)? })
    }
}

/// Layout of mapped diagnostic slot data.
#[derive(Clone, Copy)]
pub struct ParticleSlotLayout {
    capacity: u32,
    stride: u64,
    age: u64,
    lifetime: u64,
}

/// Age and lifetime of an allocated, living slot.
#[derive(Debug, Clone, Copy)]
pub struct ParticleSlot {
    /// Index within the effect allocation.
    pub index: u32,
    /// Current simulated age in seconds.
    pub age: f32,
    /// Lifetime selected at birth in seconds.
    pub lifetime: f32,
}

impl ParticleSlotLayout {
    fn index_bytes(self) -> u64 {
        u64::from(self.capacity) * size_of::<GpuIndirectIndex>() as u64
    }

    /// Number of bytes written by [ParticleReadbackView::copy_slots].
    pub fn byte_len(self) -> u64 {
        4 + self.index_bytes() + u64::from(self.capacity) * self.stride
    }

    /// Decodes only slots currently alive in the same counter sample.
    pub fn decode(self, bytes: &[u8], alive: u32) -> Option<Vec<ParticleSlot>> {
        let ping = word(bytes, 0)?;
        if ping > 1 || alive > self.capacity || (bytes.len() as u64) < self.byte_len() {
            return None;
        }
        let mut slots = Vec::with_capacity(alive as usize);
        let base = 4 + self.index_bytes();
        for row in 0..usize::try_from(alive).ok()? {
            let index = word(bytes, 4 + row * size_of::<GpuIndirectIndex>() + ping as usize * 4)?;
            if index >= self.capacity {
                return None;
            }
            let offset = base + u64::from(index) * self.stride;
            slots.push(ParticleSlot {
                index,
                age: f32::from_bits(word(bytes, (offset + self.age) as usize)?),
                lifetime: f32::from_bits(word(bytes, (offset + self.lifetime) as usize)?),
            });
        }
        Some(slots)
    }
}

fn word(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

#[cfg(test)]
#[test]
fn maps_living_slots_through_the_current_indirect_index() {
    let counters = [1_u32, 7, 1].map(u32::to_le_bytes).concat();
    assert_eq!(ParticleCounters::decode(&counters), Some(ParticleCounters {
        alive: 1, accepted: 7, drawn: 1,
    }));

    let layout = ParticleSlotLayout { capacity: 2, stride: 8, age: 0, lifetime: 4 };
    let packet = [
        1_u32,                         // Read the pong index.
        0, 1, 0, 0, 0, 0,             // Slot links for two allocated particles.
        0, 0, 0.25_f32.to_bits(), 1.5_f32.to_bits(),
    ].map(u32::to_le_bytes).concat();
    let slots = layout.decode(&packet, 1).unwrap();
    assert_eq!(slots.len(), 1);
    assert_eq!((slots[0].index, slots[0].age, slots[0].lifetime), (1, 0.25, 1.5));
    assert!(layout.decode(&packet, 3).is_none());
}
