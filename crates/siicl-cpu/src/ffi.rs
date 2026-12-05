//! The C interface in native/siicl_dynarmic.h.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

#[repr(C)]
pub struct sd_machine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sd_core {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Default)]
pub struct sd_stop {
    pub reason: u32,
    pub number: u32,
    pub pc: u64,
    pub address: u64,
    pub access: u32,
    pub kind: u32,
    pub ticks: u64,
}

unsafe extern "C" {
    pub fn sd_version() -> *const c_char;
    pub fn sd_machine_create(address_bits: u32, cores: u32) -> *mut sd_machine;
    pub fn sd_machine_destroy(m: *mut sd_machine);
    pub fn sd_map(
        m: *mut sd_machine,
        address: u64,
        size: u64,
        perm: u32,
        host: *mut c_void,
    ) -> c_int;
    pub fn sd_protect(m: *mut sd_machine, address: u64, size: u64, perm: u32) -> c_int;
    pub fn sd_unmap(m: *mut sd_machine, address: u64, size: u64) -> c_int;
    pub fn sd_read(m: *mut sd_machine, address: u64, out: *mut c_void, size: u64) -> c_int;
    pub fn sd_write(m: *mut sd_machine, address: u64, data: *const c_void, size: u64) -> c_int;
    pub fn sd_core_create(
        m: *mut sd_machine,
        processor_id: u32,
        count_ticks: c_int,
    ) -> *mut sd_core;
    pub fn sd_core_destroy(c: *mut sd_core);
    pub fn sd_get_x(c: *mut sd_core, index: u32) -> u64;
    pub fn sd_set_x(c: *mut sd_core, index: u32, value: u64);
    pub fn sd_get_sp(c: *mut sd_core) -> u64;
    pub fn sd_set_sp(c: *mut sd_core, value: u64);
    pub fn sd_get_pc(c: *mut sd_core) -> u64;
    pub fn sd_set_pc(c: *mut sd_core, value: u64);
    pub fn sd_get_v(c: *mut sd_core, index: u32, out: *mut u64);
    pub fn sd_set_v(c: *mut sd_core, index: u32, value: *const u64);
    pub fn sd_get_pstate(c: *mut sd_core) -> u32;
    pub fn sd_set_pstate(c: *mut sd_core, value: u32);
    pub fn sd_get_fpcr(c: *mut sd_core) -> u32;
    pub fn sd_set_fpcr(c: *mut sd_core, value: u32);
    pub fn sd_get_fpsr(c: *mut sd_core) -> u32;
    pub fn sd_set_fpsr(c: *mut sd_core, value: u32);
    pub fn sd_get_tpidr_el0(c: *mut sd_core) -> u64;
    pub fn sd_set_tpidr_el0(c: *mut sd_core, value: u64);
    pub fn sd_get_tpidrro_el0(c: *mut sd_core) -> u64;
    pub fn sd_set_tpidrro_el0(c: *mut sd_core, value: u64);
    pub fn sd_get_counter(c: *mut sd_core) -> u64;
    pub fn sd_set_counter(c: *mut sd_core, value: u64);
    pub fn sd_save_context(c: *mut sd_core, out: *mut crate::Context);
    pub fn sd_restore_context(c: *mut sd_core, context: *const crate::Context);
    pub fn sd_run(c: *mut sd_core, ticks: u64, out: *mut sd_stop);
    pub fn sd_halt(c: *mut sd_core);
    pub fn sd_invalidate(c: *mut sd_core, address: u64, size: u64);
}
