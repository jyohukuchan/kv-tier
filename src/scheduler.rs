use std::cmp::Reverse;
use std::collections::VecDeque;

use parking_lot::Mutex;

use crate::types::{SchedulerPolicy, TenantScope};

/// スケジューラへ投入するリクエスト仕様。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SchedulerRequest {
    pub request_id: u64,
    pub scope: TenantScope,
    pub total_tokens: u32,
    pub matched_l1_blocks: u32,
    pub matched_l2_blocks: u32,
    pub matched_l3_blocks: u32,
    pub has_state_hit: bool,
    pub estimated_restore_us: u64,
}

/// スケジューラが選択したバッチ実行決定。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScheduledDecision {
    pub request_id: u64,
    pub wait_turns: u32,
    pub starved_promoted: bool,
    pub affinity_score: u64,
}

#[derive(Clone, Debug)]
struct QueuedRequest {
    spec: SchedulerRequest,
    wait_turns: u32,
    enqueue_seq: u64,
}

impl QueuedRequest {
    #[inline]
    fn affinity_score(&self) -> u64 {
        let l1 = self.spec.matched_l1_blocks as u64 * 100;
        let l2 = self.spec.matched_l2_blocks as u64 * 20;
        let l3 = self.spec.matched_l3_blocks as u64 * 5;
        let st = if self.spec.has_state_hit { 50 } else { 0 };
        l1 + l2 + l3 + st
    }
}

struct SchedulerInner {
    queue: VecDeque<QueuedRequest>,
    next_seq: u64,
}

/// Bounded LPM（最長プレフィックス一致優先 + 最大待機ターン数による飢餓防止）スケジューラ。
pub struct RequestScheduler {
    policy: SchedulerPolicy,
    max_wait_turns: u32,
    inner: Mutex<SchedulerInner>,
}

impl RequestScheduler {
    pub fn new(policy: SchedulerPolicy, max_wait_turns: u32) -> Self {
        Self {
            policy,
            max_wait_turns,
            inner: Mutex::new(SchedulerInner {
                queue: VecDeque::new(),
                next_seq: 0,
            }),
        }
    }

    pub fn set_policy(&mut self, policy: SchedulerPolicy, max_wait_turns: u32) {
        self.policy = policy;
        self.max_wait_turns = max_wait_turns;
    }

    pub fn pending_len(&self) -> usize {
        self.inner.lock().queue.len()
    }

    pub fn enqueue(&self, spec: SchedulerRequest) {
        let mut guard = self.inner.lock();
        let seq = guard.next_seq;
        guard.next_seq += 1;
        guard.queue.push_back(QueuedRequest {
            spec,
            wait_turns: 0,
            enqueue_seq: seq,
        });
    }

    /// 最大 `max_batch` 件を選択して返し、待機中の残りリクエストの `wait_turns` を進める。
    pub fn schedule_batch(&self, max_batch: usize) -> Vec<ScheduledDecision> {
        if max_batch == 0 {
            return Vec::new();
        }
        let mut guard = self.inner.lock();
        let len = guard.queue.len();
        if len == 0 {
            return Vec::new();
        }
        let take = max_batch.min(len);
        let mut selected = Vec::with_capacity(take);

        match self.policy {
            SchedulerPolicy::Fifo => {
                for _ in 0..take {
                    if let Some(item) = guard.queue.pop_front() {
                        let score = item.affinity_score();
                        selected.push(ScheduledDecision {
                            request_id: item.spec.request_id,
                            wait_turns: item.wait_turns,
                            starved_promoted: false,
                            affinity_score: score,
                        });
                    }
                }
                for item in guard.queue.iter_mut() {
                    item.wait_turns = item.wait_turns.saturating_add(1);
                }
            }
            SchedulerPolicy::BoundedLpm => {
                let items: Vec<QueuedRequest> = guard.queue.drain(..).collect();
                let mut chosen_flags = vec![false; items.len()];

                // 1. 飢餓防止枠（wait_turns >= max_wait_turns）を最優先で選択
                let mut starved_indices: Vec<usize> = items
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| item.wait_turns >= self.max_wait_turns)
                    .map(|(i, _)| i)
                    .collect();

                starved_indices.sort_by_key(|&i| {
                    (Reverse(items[i].wait_turns), items[i].enqueue_seq)
                });

                for &idx in starved_indices.iter().take(take) {
                    chosen_flags[idx] = true;
                    let item = &items[idx];
                    selected.push(ScheduledDecision {
                        request_id: item.spec.request_id,
                        wait_turns: item.wait_turns,
                        starved_promoted: true,
                        affinity_score: item.affinity_score(),
                    });
                }

                // 2. 残枠を Cache-Aware スコア（L1 > L2 > L3 > State）降順で埋める
                if selected.len() < take {
                    let mut remaining_indices: Vec<usize> = items
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !chosen_flags[*i])
                        .map(|(i, _)| i)
                        .collect();

                    remaining_indices.sort_by_key(|&i| {
                        let item = &items[i];
                        (
                            Reverse(item.affinity_score()),
                            Reverse(item.wait_turns),
                            item.enqueue_seq,
                        )
                    });

                    let rem_take = take - selected.len();
                    for &idx in remaining_indices.iter().take(rem_take) {
                        chosen_flags[idx] = true;
                        let item = &items[idx];
                        selected.push(ScheduledDecision {
                            request_id: item.spec.request_id,
                            wait_turns: item.wait_turns,
                            starved_promoted: false,
                            affinity_score: item.affinity_score(),
                        });
                    }
                }

                // 3. 未選択リクエストの待機ターンを更新してキューへ戻す
                for (idx, mut item) in items.into_iter().enumerate() {
                    if !chosen_flags[idx] {
                        item.wait_turns = item.wait_turns.saturating_add(1);
                        guard.queue.push_back(item);
                    }
                }
            }
        }

        selected
    }
}
