// SPDX-License-Identifier: LGPL-2.1-or-later
// Historical attribution for the previous implementation, retained here:
// Port of FFmpeg 2da55bf libavcodec/h264_slice.c (h264_field_start's
// recovery point and IDR marking, h264_select_output_frame's reorder
// depth estimate and output gate), libavcodec/h264_refs.c
// (ff_h264_execute_ref_pic_marking's unmarked random access point
// heuristic and its MMCO 5 reset) and libavcodec/h264dec.c
// (decode_nal_units' per-packet SEI reset and has_recovery_point,
// send_next_delayed_frame, ff_h264_flush_change, h264_decode_flush).
// Copyright (c) 2003 Michael Niedermayer <michaelni@gmx.at>
//
// This file is free software; you can redistribute it and/or modify it under
// the terms of the GNU Lesser General Public License as published by the Free
// Software Foundation; either version 2.1, or (at your option) any later version.
// It is distributed WITHOUT ANY WARRANTY; without even the implied warranty
// of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE-LGPL.

//! H.264 §D.2.8 random access. Decode references immediately, but start
//! presentation only when the output DPB releases the entry picture.
//! Thus an open GOP's leading B pictures stay hidden even if the decoder
//! reconstructed the entry picture first. No second reorder queue is needed.

#[derive(Clone, Copy, Default)]
pub(crate) struct Recovery {
    count: Option<u32>,
    target: Option<u32>,
    presenting: bool,
}

impl Recovery {
    pub fn announce(&mut self, count: u32) {
        if !self.presenting {
            self.count = Some(self.count.map_or(count, |old| old.min(count)));
        }
    }

    /// Mark a picture in decoding order. Only a complete picture can
    /// carry the mark through the DPB to `present`.
    pub fn entry(&mut self, number: u32, bits: u32, idr: bool, intra: bool, reference: bool) -> bool {
        if self.presenting {
            return false;
        }
        if idr {
            self.count = None;
            self.target = None;
            return true;
        }
        if let Some(count) = self.count.take() {
            let mask = (1u32 << bits) - 1;
            // Compare distances in frame_num space, not decode order. A
            // later refresh cannot postpone a closer recovery point. A
            // count outside 0..MaxFrameNum is not a valid offset (D.2.8).
            if count <= mask && self.target.is_none_or(|old| count < (old.wrapping_sub(number) & mask)) {
                if count == 0 {
                    self.target = None;
                    return true;
                }
                self.target = Some(number.wrapping_add(count) & mask);
            }
        }
        match self.target {
            // A disposable picture can have the same frame_num as the
            // reference picture that follows it.
            Some(target) if reference && target == number => {
                self.target = None;
                true
            }
            Some(_) => false,
            None => intra,
        }
    }

    pub fn present(&mut self, entry: bool) -> bool {
        self.presenting |= entry;
        self.presenting
    }

    pub fn announced(&self) -> bool {
        self.count.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::Recovery;

    #[test]
    fn overlapping_refresh_selects_the_first_reference_across_wrap() {
        let mut gate = Recovery::default();
        gate.announce(5);
        assert!(!gate.entry(14, 4, false, true, true));
        gate.announce(1);
        assert!(!gate.entry(15, 4, false, true, true));
        gate.announce(6);
        assert!(!gate.entry(0, 4, false, false, false));
        let hit = gate.entry(0, 4, false, false, true);
        assert!(!gate.present(false));
        assert!(gate.present(hit));
        assert!(gate.present(false));
    }

    #[test]
    fn out_of_range_refresh_does_not_turn_into_a_zero_distance_entry() {
        let mut gate = Recovery::default();
        gate.announce(16);
        assert!(!gate.entry(3, 4, false, false, true));
        assert!(!gate.present(false));
        let intra = gate.entry(4, 4, false, true, true);
        assert!(gate.present(intra));
    }

    #[test]
    fn refresh_wraps_and_waits_for_the_reference_in_output_order() {
        let mut access = Recovery::default();
        access.announce(3);
        assert!(!access.entry(14, 4, false, false, true));
        assert!(!access.entry(15, 4, false, false, true));
        assert!(!access.entry(0, 4, false, false, true));
        assert!(!access.entry(1, 4, false, false, false));
        let entry = access.entry(1, 4, false, false, true);
        assert!(!access.present(false));
        assert!(access.present(entry));
        assert!(access.present(false));
    }

    #[test]
    fn idr_supersedes_refresh_and_later_messages_do_not_suspend_playback() {
        let mut access = Recovery::default();
        access.announce(9);
        assert!(!access.entry(4, 4, false, true, true));
        let idr = access.entry(0, 4, true, true, true);
        assert!(access.present(idr));
        access.announce(8);
        assert!(access.present(false));
    }

    #[test]
    fn immediate_refresh_can_start_on_a_predictive_picture() {
        let mut access = Recovery::default();
        assert!(!access.entry(6, 4, false, false, true));
        access.announce(0);
        let entry = access.entry(7, 4, false, false, true);
        assert!(access.present(entry));
    }
}
