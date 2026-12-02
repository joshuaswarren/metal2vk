//! C callers pass NULL with a zero count for an empty array. The C API must take
//! that as an empty slice: `slice::from_raw_parts` needs a non-null pointer even
//! for length 0, and debug builds abort on the violation.

mod common;

use std::ptr::{null, null_mut};

use metal2vk::capi::*;

#[test]
fn null_with_zero_count_is_an_empty_array() {
    if !common::gpu_enabled() {
        eprintln!("SKIP C API empty-array test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    unsafe {
        let mut d = null_mut();
        assert_eq!(m2v_device_new(&mut d), m2v_status::OK);
        let mut l = null_mut();
        assert_eq!(m2v_library_from_bytes(d, null(), 0, &mut l), m2v_status::INVALID, "an empty library");
        let bytes = std::fs::read(common::fixture("descriptors.m2vlib")).expect("fixture");
        assert_eq!(m2v_library_from_bytes(d, bytes.as_ptr(), bytes.len(), &mut l), m2v_status::OK);
        let mut p = null_mut();
        // The constants are read before the policy gate, which refuses an unverified kernel with no reference.
        assert_eq!(m2v_device_create_pipeline(d, l, c"add_scalar".as_ptr(), null(), 0, &mut p), m2v_status::UNSUPPORTED);
        let mut q = null_mut();
        assert_eq!(m2v_device_create_queue(d, &mut q), m2v_status::OK);
        m2v_queue_submit(q, null(), 0, None, null_mut());
        m2v_queue_release(q);
        m2v_library_release(l);
        m2v_device_release(d);
    }
}
