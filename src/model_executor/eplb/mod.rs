//! Expert Parallelism Load Balancing (EPLB) for MoE models.
//!
//! Computes redundant expert replication and balanced rank placement from
//! historical per-step token counts (`rebalance_experts_global`,
//! `batch_greedy_indices`).

pub mod policy;
