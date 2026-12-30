use super::*;

#[test]
fn t2_incident_clamps_5120_requested_against_5024_free_and_928_reserve_to_4096() {
    let res = clamp_vram_budget(Some(5120), 5024, 928).unwrap();
    assert_eq!(res.requested_mb, Some(5120));
    assert_eq!(res.physical_free_mb, 5024);
    assert_eq!(res.reserve_mb, 928);
    assert_eq!(res.clamped_mb, 4096);
    assert_eq!(res.reason, ClampReason::ClampedToAvailable);
}

#[test]
fn free_less_or_equal_reserve_fails_gracefully() {
    assert_eq!(
        clamp_vram_budget(Some(4096), 928, 928),
        Err(VramBudgetError::InsufficientFreeVram {
            physical_free_mb: 928,
            reserve_mb: 928,
        })
    );
    assert_eq!(
        clamp_vram_budget(None, 500, 928),
        Err(VramBudgetError::InsufficientFreeVram {
            physical_free_mb: 500,
            reserve_mb: 928,
        })
    );
}

#[test]
fn auto_available_and_within_budget_and_zero_requested_behave_cleanly() {
    let auto = clamp_vram_budget(None, 8192, 350).unwrap();
    assert_eq!(auto.clamped_mb, 7842);
    assert_eq!(auto.reason, ClampReason::AutoAvailable);

    let within = clamp_vram_budget(Some(3072), 5024, 928).unwrap();
    assert_eq!(within.clamped_mb, 3072);
    assert_eq!(within.reason, ClampReason::WithinBudget);

    assert_eq!(
        clamp_vram_budget(Some(0), 5024, 928),
        Err(VramBudgetError::ZeroRequestedBudget)
    );
}
