//! Window executor pool: a fixed set of worker threads, each owning
//! one compute slot (a CPU scratch or a CUDA slot on one GPU), fed
//! by a shared queue. File pipelines submit extracted windows and
//! collect results in order; with several slots (multiple GPUs or
//! parallel windows per GPU) windows compute concurrently while the
//! crossfade accumulation stays sequential and exact.

use std::sync::mpsc::{channel, Receiver, Sender};
use voice_isolator_core::{GpuEngine, GpuSlot, Model, Policy};
use std::sync::Arc;

pub enum SlotSpec {
    Cpu,
    Cuda(GpuSlot),
}

struct Job {
    audio: Vec<f32>,
    policy: Policy,
    reply: Sender<Result<Vec<f32>, String>>,
}

#[derive(Clone)]
pub struct WindowPool {
    sender: Sender<Job>,
    pub label: String,
    pub slots: usize,
    /// Windows one file may keep in flight.
    pub in_flight_limit: usize,
}

impl WindowPool {
    /// Spawns one worker per slot inside `scope`. Workers exit when
    /// every pool clone is dropped.
    pub fn spawn<'scope, 'env>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        model: &'env Model,
        specs: Vec<SlotSpec>,
        label: String,
    ) -> WindowPool
    where
        'env: 'scope,
    {
        let (sender, receiver) = channel::<Job>();
        let receiver = Arc::new(std::sync::Mutex::new(receiver));
        let slots = specs.len().max(1);
        for spec in specs {
            let receiver = Arc::clone(&receiver);
            scope.spawn(move || {
                let mut cpu_scratch = match &spec {
                    SlotSpec::Cpu => Some(model.window_scratch()),
                    SlotSpec::Cuda(_) => None,
                };
                let mut spec = spec;
                loop {
                    let job = {
                        let guard = receiver.lock().unwrap();
                        guard.recv()
                    };
                    let job = match job {
                        Ok(job) => job,
                        Err(_) => break,
                    };
                    let result = match &mut spec {
                        SlotSpec::Cpu => Ok(model.forward_window(
                            &job.audio,
                            job.policy,
                            cpu_scratch.as_mut().unwrap(),
                        )),
                        SlotSpec::Cuda(slot) => slot.forward_window(&job.audio, job.policy),
                    };
                    let _ = job.reply.send(result);
                }
            });
        }
        WindowPool { sender, label, slots, in_flight_limit: 1 }
    }

    /// Like `spawn`, but workers own an `Arc<Model>` so the pool
    /// can outlive any scope (the `serve` server). Workers exit
    /// when every pool clone is dropped.
    pub fn spawn_owned(model: Arc<Model>, specs: Vec<SlotSpec>, label: String) -> WindowPool {
        let (sender, receiver) = channel::<Job>();
        let receiver = Arc::new(std::sync::Mutex::new(receiver));
        let slots = specs.len().max(1);
        for spec in specs {
            let receiver = Arc::clone(&receiver);
            let model = Arc::clone(&model);
            std::thread::spawn(move || {
                let mut cpu_scratch = match &spec {
                    SlotSpec::Cpu => Some(model.window_scratch()),
                    SlotSpec::Cuda(_) => None,
                };
                let mut spec = spec;
                loop {
                    let job = {
                        let guard = receiver.lock().unwrap();
                        guard.recv()
                    };
                    let job = match job {
                        Ok(job) => job,
                        Err(_) => break,
                    };
                    let result = match &mut spec {
                        SlotSpec::Cpu => Ok(model.forward_window(
                            &job.audio,
                            job.policy,
                            cpu_scratch.as_mut().unwrap(),
                        )),
                        SlotSpec::Cuda(slot) => slot.forward_window(&job.audio, job.policy),
                    };
                    let _ = job.reply.send(result);
                }
            });
        }
        WindowPool { sender, label, slots, in_flight_limit: 1 }
    }

    pub fn submit(&self, audio: Vec<f32>, policy: Policy) -> Receiver<Result<Vec<f32>, String>> {
        let (reply, receiver) = channel();
        // A dead pool surfaces as a disconnected reply channel,
        // which the pipeline reports as a window error.
        let _ = self.sender.send(Job { audio, policy, reply });
        receiver
    }
}

pub fn cpu_specs(count: usize) -> Vec<SlotSpec> {
    (0..count.max(1)).map(|_| SlotSpec::Cpu).collect()
}

pub fn cuda_spec(engine: Arc<GpuEngine>) -> Result<SlotSpec, String> {
    Ok(SlotSpec::Cuda(GpuSlot::new(engine)?))
}
