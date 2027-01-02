use super::*;
use crate::DataType;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    fn no_op(_: *const ()) {}
    fn clone_waker(ptr: *const ()) -> RawWaker {
        RawWaker::new(ptr, &VTABLE)
    }
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone_waker, no_op, no_op, no_op);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut pinned = std::pin::pin!(fut);
    match Pin::as_mut(&mut pinned).poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("MockInferenceEngine future unexpectedly returned Pending"),
    }
}

#[test]
fn test_trait_object_creation() {
    // Verify trait objects can be created (compile-time check)
    let _engine: Box<dyn InferenceEngine> = Box::new(crate::tests::MockInferenceEngine);
    let _store: Box<dyn VectorStore> = Box::new(crate::tests::MockVectorStore);
}

#[test]
fn logits_mode_and_forward_exec_options_defaults() {
    assert_eq!(LogitsMode::default(), LogitsMode::FullChunkCapped);
    let opts = ForwardExecOptions::default();
    assert_eq!(opts.logits_mode, LogitsMode::FullChunkCapped);
    assert!(opts.adapter_id.is_none());
    assert!(opts.wire_dtype.is_none());
}

#[test]
fn forward_activations_with_options_default_delegates_to_adapter_and_wire() {
    let mut engine = crate::tests::MockInferenceEngine;
    let payload = TensorPayload::new(vec![1, 1, 4], DataType::Fp32, vec![0u8; 16]);

    let out_default = block_on_ready(engine.forward_activations_with_options(
        payload.clone(),
        SessionId(1),
        ForwardExecOptions {
            adapter_id: Some("lora-a".to_string()),
            wire_dtype: None,
            logits_mode: LogitsMode::LastTokenOnly,
        },
    ))
    .expect("default options delegation");
    assert_eq!(out_default.shape, vec![1, 1, 4]);

    let out_wire = block_on_ready(engine.forward_activations_with_options(
        payload,
        SessionId(2),
        ForwardExecOptions {
            adapter_id: None,
            wire_dtype: Some(crate::WireDType::F16),
            logits_mode: LogitsMode::SkipPrefill,
        },
    ))
    .expect("wire options delegation");
    assert_eq!(out_wire.shape, vec![1, 1, 4]);
}
