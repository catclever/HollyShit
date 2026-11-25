import math
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

# Ensure workspace root is at the front of sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    GodEncoderCUDA,
    MultiViewReconstructionHeadsCUDA,
    project_to_sphere,
)
from training.losses.phase0_god_manifold_loss import (
    GodManifoldLossWeights,
    ManifoldFIFOQueue,
    _compute_participation_ratio,
    compute_cloud_and_mixup_loss,
    compute_god_manifold_loss,
    evaluate_god_manifold_health,
)
from training.train_phase0_v3_cuda import (
    infer_teacher_arch_from_ckpt,
    load_mlx_safetensors_into_torch,
    sample_contiguous_triplets_from_loader,
    save_phase0_v3_checkpoint,
)


def _get_test_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_synthetic_5teacher_manifold_data(
    num_samples: int,
    emb_dims: list[int],
    latent_dim: int = 512,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
):
    """
    Constructs a synthetic 5-teacher clause dataset with:
      - Full-rank isotropic underlying semantics across `num_samples` clauses in `latent_dim`
        dimensions (organized as semantic neighbor pairs so each clause has a well-defined
        neighbor while spanning all `latent_dim` directions isotropically)
      - Smooth contiguous trajectory triplets (u_prev -> u_curr -> u_next)
      - 5 distinct teacher observation projections into `emb_dims`
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    half_n = num_samples // 2
    base_u = F.normalize(torch.randn(half_n, latent_dim, generator=gen), p=2, dim=-1)
    delta_u = F.normalize(torch.randn(half_n, latent_dim, generator=gen), p=2, dim=-1)

    u_even = base_u
    u_odd = F.normalize(0.65 * base_u + 0.76 * delta_u, p=2, dim=-1)

    u = torch.empty((num_samples, latent_dim), dtype=torch.float32)
    u[0::2] = u_even
    u[1::2] = u_odd

    u_prev = u_even
    u_curr = u_odd
    u_next = F.normalize(0.25 * base_u + 0.97 * delta_u, p=2, dim=-1)

    teacher_embs = []
    embs_prev = []
    embs_curr = []
    embs_next = []

    for dim_m in emb_dims:
        proj = torch.randn(latent_dim, dim_m, generator=gen) / math.sqrt(float(latent_dim))
        scale_m = math.sqrt(float(dim_m))
        teacher_embs.append((F.normalize(u @ proj, p=2, dim=-1) * scale_m).to(device))
        embs_prev.append((F.normalize(u_prev @ proj, p=2, dim=-1) * scale_m).to(device))
        embs_curr.append((F.normalize(u_curr @ proj, p=2, dim=-1) * scale_m).to(device))
        embs_next.append((F.normalize(u_next @ proj, p=2, dim=-1) * scale_m).to(device))

    return teacher_embs, (embs_prev, embs_curr, embs_next)


def test_components_and_backward_pass():
    print("\n--- [Test 1] Component Shapes, Dirichlet Cloud, Sphere Projection & Gradients ---")
    device = _get_test_device()
    emb_dims = [1024, 3584, 1792, 2048, 1792]
    d_model = 1024
    z_dim = 1024
    bsz = 16

    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model).to(device)
    god_encoder = GodEncoderCUDA(d_model=d_model, z_dim=z_dim, sphere_scale=True).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims).to(device)
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).to(device)

    embs = [torch.randn(bsz, dim, device=device) for dim in emb_dims]

    # 1. Verify Dirichlet weights + modality dropout constraints
    w = fuser.sample_dirichlet_weights(
        batch_size=bsz, alpha=1.0, drop_prob=0.3, min_active=2, device=device
    )
    assert w.shape == (bsz, 5), f"Unexpected Dirichlet weight shape: {w.shape}"
    assert torch.allclose(w.sum(dim=-1), torch.ones(bsz, device=device), atol=1e-4)
    active_counts = (w > 0).sum(dim=-1)
    assert torch.all(active_counts >= 2), f"Expected >= 2 active views per sample, got {active_counts}"

    # 2. Verify forward with 1D global weights, 2D per-sample weights, and forward_cloud
    f_mean = fuser(embs, weights=None)
    f_global = fuser(embs, weights=[0.2, 0.2, 0.2, 0.2, 0.2])
    f_per_sample = fuser(embs, weights=w)
    f_cloud, w_cloud = fuser.forward_cloud(embs, alpha=1.0, drop_prob=0.15, return_weights=True)
    assert f_mean.shape == (bsz, d_model)
    assert torch.allclose(f_mean, f_global, atol=1e-4)
    assert f_per_sample.shape == (bsz, d_model)
    assert f_cloud.shape == (bsz, d_model) and w_cloud.shape == (bsz, 5)

    # 3. Verify GodEncoder sphere scaling vs raw output
    z_sphere = god_encoder(f_mean, normalize_sphere=True)
    z_raw = god_encoder(f_mean, normalize_sphere=False)
    norms = z_sphere.norm(dim=-1)
    expected_norm = math.sqrt(float(z_dim))
    assert torch.allclose(
        norms, torch.full_like(norms, expected_norm), atol=1e-2
    ), f"Expected norm {expected_norm}, got {norms[:4]}"
    assert not torch.allclose(z_raw.norm(dim=-1), norms, atol=1e-2)

    # 4. Verify full loss forward + backward gradient flow through all 4 modules
    loss, metrics, _ = compute_god_manifold_loss(
        fuser=fuser,
        god_encoder=god_encoder,
        recon_heads=recon_heads,
        teacher_embs=embs,
        next_clause_head=next_head,
    )
    loss.backward()

    for name, module in [
        ("SensoryFuserCUDA", fuser),
        ("GodEncoderCUDA", god_encoder),
        ("MultiViewReconstructionHeadsCUDA", recon_heads),
        ("AsymmetricNextClauseHeadCUDA", next_head),
    ]:
        grad_norms = [p.grad.norm().item() for p in module.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(
            math.isfinite(g) and g > 0.0 for g in grad_norms
        ), f"Missing or zero gradients in {name}: {grad_norms}"

    # 5. Verify MPS LayerNorm backward parity against CPU
    if device.type == "mps":
        torch.manual_seed(314)
        leg_fuser_cpu = SensoryFuserCUDA(emb_dims=[64, 128, 96, 80, 64], d_model=128)
        leg_god_cpu = GodEncoderCUDA(128, 128, sphere_scale=True)
        leg_rec_cpu = MultiViewReconstructionHeadsCUDA(128, [64, 128, 96, 80, 64])
        embs_cpu = [torch.randn(16, d) for d in [64, 128, 96, 80, 64]]

        leg_fuser_mps = SensoryFuserCUDA(emb_dims=[64, 128, 96, 80, 64], d_model=128).to(device)
        leg_god_mps = GodEncoderCUDA(128, 128, sphere_scale=True).to(device)
        leg_rec_mps = MultiViewReconstructionHeadsCUDA(128, [64, 128, 96, 80, 64]).to(device)
        leg_fuser_mps.load_state_dict(leg_fuser_cpu.state_dict())
        leg_god_mps.load_state_dict(leg_god_cpu.state_dict())
        leg_rec_mps.load_state_dict(leg_rec_cpu.state_dict())
        embs_mps = [e.to(device) for e in embs_cpu]

        cfg_deterministic = GodManifoldLossWeights(modality_drop_prob=0.0)
        torch.manual_seed(777)
        l_cpu, _, _ = compute_god_manifold_loss(
            leg_fuser_cpu, leg_god_cpu, leg_rec_cpu, embs_cpu, weights=cfg_deterministic
        )
        l_cpu.backward()
        torch.manual_seed(777)
        l_mps, _, _ = compute_god_manifold_loss(
            leg_fuser_mps, leg_god_mps, leg_rec_mps, embs_mps, weights=cfg_deterministic
        )
        l_mps.backward()
        for idx in range(5):
            g_cpu = leg_fuser_cpu.adapters[idx].norm.weight.grad
            g_mps = leg_fuser_mps.adapters[idx].norm.weight.grad.cpu()
            assert torch.isfinite(g_mps).all(), f"Non-finite MPS adapter {idx} LayerNorm grad"
            rel_err = (g_cpu - g_mps).norm() / g_cpu.norm().clamp(min=1e-6)
            assert rel_err < 5e-2, f"MPS LayerNorm grad mismatch on adapter {idx}: rel_err={rel_err:.4f}"

    print(f"  [OK] All 4 modules have finite non-zero gradients. Initial total_loss={metrics['total_loss']:.4f}")


def test_150_step_synthetic_manifold_convergence():
    print("\n--- [Test 2] Synthetic 5-Teacher Manifold Distillation Loop (N=1024 Pool, B=256) ---")
    torch.manual_seed(42)
    np.random.seed(42)
    device = _get_test_device()
    print(f"  Running training verification on device: {device}")

    pool_size = 1024
    bsz = 256
    emb_dims = [1024, 3584, 1792, 2048, 1792]
    d_model = 1024
    z_dim = 1024

    pool_teacher_embs, pool_triplet_embs = build_synthetic_5teacher_manifold_data(
        num_samples=pool_size, emb_dims=emb_dims, latent_dim=512, device=device, seed=42
    )
    gt_raw_pr, gt_white_pr = _compute_participation_ratio(pool_teacher_embs[0])
    print(f"  [Ground-Truth Teacher 0 Pool (N={pool_size}, D=1024)] PR={max(gt_raw_pr, gt_white_pr):.1f}")

    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model).to(device)
    god_encoder = GodEncoderCUDA(d_model=d_model, z_dim=z_dim, sphere_scale=True).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims).to(device)
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).to(device)

    core_params = (
        list(fuser.parameters())
        + list(god_encoder.parameters())
        + list(next_head.parameters())
    )
    recon_params = list(recon_heads.parameters())
    params = core_params + recon_params
    optimizer = optim.AdamW(
        [
            {"params": core_params, "lr": 2.0e-3, "base_lr": 2.0e-3},
            {"params": recon_params, "lr": 5.0e-3, "base_lr": 5.0e-3},
        ],
        weight_decay=1e-4,
    )
    manifold_queue = ManifoldFIFOQueue(max_size=512)

    weights = GodManifoldLossWeights(
        w_recon=3.5,
        w_rel=2.0,
        w_cloud=1.0,
        w_iso=1.3,
        w_unif=0.5,
        w_momentum=0.3,
        w_next=0.5,
        dirichlet_alpha=1.5,
        modality_drop_prob=0.10,
    )

    eval_batch_embs = [e[:bsz] for e in pool_teacher_embs]
    eval_triplet_embs = tuple([e[: (bsz // 2)] for e in group] for group in pool_triplet_embs)

    with torch.no_grad():
        z_eval_pool = god_encoder(fuser(pool_teacher_embs), normalize_sphere=True)
    init_health = evaluate_god_manifold_health(
        fuser=fuser,
        god_encoder=god_encoder,
        recon_heads=recon_heads,
        teacher_embs=eval_batch_embs,
        next_clause_head=next_head,
        triplet_teacher_embs=eval_triplet_embs,
        z_eval_pool=z_eval_pool,
        dirichlet_alpha=1.5,
        modality_drop_prob=0.10,
    )
    print(
        f"  [Step   0] PR={init_health['participation_ratio']:.1f} | "
        f"ReconCos={init_health['mean_teacher_recon_cos']:.3f} | "
        f"RelSpearman={init_health['relational_spearman']:.3f} | "
        f"MidpointCos={init_health['midpoint_cavity_recon_cos']:.3f} | "
        f"CloudTop1={init_health['cloud_view_top1_acc']:.3f} | "
        f"NextTop1={init_health['next_clause_top1_acc']:.3f}"
    )

    total_steps = 240
    num_batches = pool_size // bsz
    trip_bsz = bsz // 2

    for step in range(1, total_steps + 1):
        if step < 12:
            lr_mult = step / 12.0
        else:
            prog = (step - 12.0) / float(total_steps - 12)
            lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        b_idx = (step - 1) % num_batches
        s0, s1 = b_idx * bsz, (b_idx + 1) * bsz
        t0, t1 = b_idx * trip_bsz, (b_idx + 1) * trip_bsz

        batch_embs = [e[s0:s1] for e in pool_teacher_embs]
        triplet_embs = tuple([e[t0:t1] for e in group] for group in pool_triplet_embs)

        optimizer.zero_grad(set_to_none=True)
        loss, metrics, _ = compute_god_manifold_loss(
            fuser=fuser,
            god_encoder=god_encoder,
            recon_heads=recon_heads,
            teacher_embs=batch_embs,
            next_clause_head=next_head,
            triplet_teacher_embs=triplet_embs,
            weights=weights,
            manifold_queue=manifold_queue,
            enqueue_to_queue=(step >= 15),
        )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=1.0))
        assert math.isfinite(grad_norm), f"Non-finite gradient norm at step {step}: {grad_norm}"
        optimizer.step()

        if step % 40 == 0 or step == total_steps:
            with torch.no_grad():
                z_eval_pool = god_encoder(fuser(pool_teacher_embs), normalize_sphere=True)
            h = evaluate_god_manifold_health(
                fuser=fuser,
                god_encoder=god_encoder,
                recon_heads=recon_heads,
                teacher_embs=eval_batch_embs,
                next_clause_head=next_head,
                triplet_teacher_embs=eval_triplet_embs,
                z_eval_pool=z_eval_pool,
                dirichlet_alpha=1.5,
                modality_drop_prob=0.10,
            )
            print(
                f"  [Step {step:3d}] Loss={metrics['total_loss']:.4f} | "
                f"PR={h['participation_ratio']:.1f} | "
                f"ReconCos={h['mean_teacher_recon_cos']:.3f} | "
                f"RelSpearman={h['relational_spearman']:.3f} | "
                f"MidpointCos={h['midpoint_cavity_recon_cos']:.3f} | "
                f"CloudTop1={h['cloud_view_top1_acc']:.3f} | "
                f"NextTop1={h['next_clause_top1_acc']:.3f} | "
                f"AdjAUC={h['adjacent_auc']:.3f}"
            )

    with torch.no_grad():
        z_eval_pool = god_encoder(fuser(pool_teacher_embs), normalize_sphere=True)
    final_health = evaluate_god_manifold_health(
        fuser=fuser,
        god_encoder=god_encoder,
        recon_heads=recon_heads,
        teacher_embs=eval_batch_embs,
        next_clause_head=next_head,
        triplet_teacher_embs=eval_triplet_embs,
        z_eval_pool=z_eval_pool,
        dirichlet_alpha=1.5,
        modality_drop_prob=0.10,
    )

    assert (
        final_health["participation_ratio"] > 150.0
    ), f"Expected participation_ratio > 150.0, got {final_health['participation_ratio']:.2f}"
    assert (
        final_health["mean_teacher_recon_cos"] > 0.90
    ), f"Expected mean_teacher_recon_cos > 0.90, got {final_health['mean_teacher_recon_cos']:.4f}"
    assert (
        final_health["relational_spearman"] > 0.85
    ), f"Expected relational_spearman > 0.85, got {final_health['relational_spearman']:.4f}"
    assert (
        final_health["midpoint_cavity_recon_cos"] > 0.85
    ), f"Expected midpoint_cavity_recon_cos > 0.85, got {final_health['midpoint_cavity_recon_cos']:.4f}"
    assert (
        final_health["cloud_view_top1_acc"] > 0.85
    ), f"Expected cloud_view_top1_acc > 0.85, got {final_health['cloud_view_top1_acc']:.4f}"

    # Verify checkpoint export & Phase 1 compatibility (`infer_teacher_arch_from_ckpt` + `load_mlx_safetensors_into_torch`)
    print("\n--- [Test 3] Checkpoint Safetensors Export & Phase 1 Compatibility ---")
    with tempfile.TemporaryDirectory() as tmp_dir:
        with torch.no_grad():
            z_final = god_encoder(fuser(eval_batch_embs))
            z_mean_stat = z_eval_pool.mean(dim=0)
            z_std_stat = z_eval_pool.std(dim=0, unbiased=True)

        ckpt_dir = save_phase0_v3_checkpoint(
            out_dir=tmp_dir,
            prefix="p0_v3_test",
            step=150,
            fuser=fuser,
            god_encoder=god_encoder,
            recon_heads=recon_heads,
            next_clause_head=next_head,
            optimizer=optimizer,
            z_mean_stat=z_mean_stat,
            z_std_stat=z_std_stat,
            health_metrics=final_health,
        )

        fuser_path, god_path, inferred_dims, inferred_d_model, inferred_z_dim = (
            infer_teacher_arch_from_ckpt(ckpt_dir)
        )
        assert inferred_dims == emb_dims, f"Mismatch in inferred emb_dims: {inferred_dims}"
        assert inferred_d_model == d_model, f"Mismatch in inferred d_model: {inferred_d_model}"
        assert inferred_z_dim == z_dim, f"Mismatch in inferred z_dim: {inferred_z_dim}"

        fuser_reloaded = SensoryFuserCUDA(emb_dims=inferred_dims, d_model=inferred_d_model).to(device)
        god_reloaded = GodEncoderCUDA(
            d_model=inferred_d_model, z_dim=inferred_z_dim, sphere_scale=True
        ).to(device)
        load_mlx_safetensors_into_torch(fuser_reloaded, fuser_path)
        load_mlx_safetensors_into_torch(god_reloaded, god_path)

        with torch.no_grad():
            z_reloaded = god_reloaded(fuser_reloaded(eval_batch_embs))
        max_diff = (z_final - z_reloaded).abs().max().item()
        assert max_diff < 1e-4, f"Reloaded model output mismatch: max_diff={max_diff}"

        manifold_stats = torch.load(os.path.join(ckpt_dir, "manifold_stats.pt"), map_location="cpu")
        assert "z_mean" in manifold_stats and "z_std" in manifold_stats and "health_metrics" in manifold_stats
        print(
            f"  [OK] Checkpoint verified at {ckpt_dir} | max reload diff={max_diff:.2e} | "
            f"inferred_dims={inferred_dims}"
        )


def test_contiguous_triplet_sampler():
    print("\n--- [Test 4] Contiguous Triplet Sampler from Loader Buffer ---")
    device = _get_test_device()

    class _DummyChunkLoader:
        def __init__(self):
            self.active_chunk_embs = [
                np.arange(100 * 8, dtype=np.float32).reshape(100, 8),
                np.arange(100 * 16, dtype=np.float32).reshape(100, 16),
            ]

    loader = _DummyChunkLoader()
    triplets = sample_contiguous_triplets_from_loader(loader, num_triplets=12, device=device)
    assert triplets is not None
    embs_prev, embs_curr, embs_next = triplets
    assert len(embs_prev) == 2 and embs_prev[0].shape == (12, 8)
    diff_01 = (embs_curr[0].cpu() - embs_prev[0].cpu())
    diff_12 = (embs_next[0].cpu() - embs_curr[0].cpu())
    assert torch.allclose(
        diff_01, torch.full_like(diff_01, 8.0), atol=1e-4
    ), f"Expected diff_01 == 8.0, got {diff_01[0]}"
    assert torch.allclose(
        diff_12, torch.full_like(diff_12, 8.0), atol=1e-4
    ), f"Expected diff_12 == 8.0, got {diff_12[0]}"
    print("  [OK] Contiguous triplet sampler verified.")


def test_amp_fp16_and_bf16_overflow_safety():
    print("\n--- [Test 5] AMP FP16 (c10::Half) & BF16 Overflow Regression Check ---")
    from training.train_phase0_v3_cuda import get_phase0_v3_parser

    parser = get_phase0_v3_parser()
    parsed = parser.parse_args([])
    assert parsed.mixed_precision == "auto", f"Expected mixed_precision='auto', got {parsed.mixed_precision}"

    # Test on CPU with z_dim=1024 so 1024x1024 covariance Frobenius sums & Half diagonal masks are stressed
    emb_dims = [64, 128, 96, 80, 64]
    d_model = 256
    z_dim = 1024
    bsz = 32

    torch.manual_seed(77)
    # 0) Stress project_to_sphere with extreme FP16 magnitudes (where sum(z^2) > 65504 and tiny subnormals)
    z_big_half = torch.full((4, z_dim), 50.0, dtype=torch.float16)  # sum(z^2) = 2.56e6 >> 65504
    z_tiny_half = torch.full((4, z_dim), 1e-6, dtype=torch.float16)
    p_big = project_to_sphere(z_big_half, scale_sqrt_d=True)
    p_tiny = project_to_sphere(z_tiny_half, scale_sqrt_d=True)
    assert p_big.dtype == torch.float16 and torch.isfinite(p_big).all()
    assert p_tiny.dtype == torch.float16 and torch.isfinite(p_tiny).all()
    assert torch.allclose(p_big.float().norm(dim=-1), torch.full((4,), math.sqrt(z_dim)), atol=5e-2)

    # 1) Pure FP16 (.half()) modules + Half teacher embeddings + Half s_consensus
    fuser_fp16 = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model).half()
    god_fp16 = GodEncoderCUDA(d_model=d_model, z_dim=z_dim, sphere_scale=True).half()
    recon_fp16 = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims).half()
    next_fp16 = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).half()

    embs_fp16 = [torch.randn(bsz, d, dtype=torch.float16) for d in emb_dims]
    trip_fp16 = tuple(
        [torch.randn(8, d, dtype=torch.float16) for d in emb_dims] for _ in range(3)
    )
    queue_fp16 = ManifoldFIFOQueue(max_size=128)
    queue_fp16.enqueue(torch.randn(64, z_dim, dtype=torch.float16))

    # Directly stress compute_cloud_and_mixup_loss with an explicit float16 s_consensus matrix
    s_cons_half = torch.randn(bsz, bsz, dtype=torch.float16)
    f_mean_half = fuser_fp16(embs_fp16)
    z_mean_half = god_fp16(f_mean_half)
    loss_cloud_half = compute_cloud_and_mixup_loss(
        f_mean=f_mean_half,
        z_mean=z_mean_half,
        z_view_a=z_mean_half,
        z_view_b=z_mean_half,
        teacher_embs=embs_fp16,
        s_consensus=s_cons_half,
        god_encoder=god_fp16,
        recon_heads=recon_fp16,
    )
    assert torch.isfinite(loss_cloud_half), f"Non-finite FP16 cloud loss: {loss_cloud_half}"

    loss_fp16, metrics_fp16, _ = compute_god_manifold_loss(
        fuser=fuser_fp16,
        god_encoder=god_fp16,
        recon_heads=recon_fp16,
        teacher_embs=embs_fp16,
        next_clause_head=next_fp16,
        triplet_teacher_embs=trip_fp16,
        manifold_queue=queue_fp16,
    )
    assert torch.isfinite(loss_fp16), f"Non-finite FP16 total loss: {loss_fp16}"
    loss_fp16.backward()
    for name, mod in [
        ("fuser", fuser_fp16),
        ("god_encoder", god_fp16),
        ("recon_heads", recon_fp16),
        ("next_head", next_fp16),
    ]:
        grads_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in mod.parameters()
            if p.requires_grad
        )
        assert grads_ok, f"Invalid/NaN/Inf FP16 gradients in {name}"

    health_fp16 = evaluate_god_manifold_health(
        fuser=fuser_fp16,
        god_encoder=god_fp16,
        recon_heads=recon_fp16,
        teacher_embs=embs_fp16,
        next_clause_head=next_fp16,
        triplet_teacher_embs=trip_fp16,
        z_eval_pool=queue_fp16.get(),
    )
    for k, v in health_fp16.items():
        assert math.isfinite(v), f"Non-finite FP16 health metric {k}={v}"

    # 2) CPU bfloat16 autocast forward + backward + health evaluation
    fuser_f32 = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model)
    god_f32 = GodEncoderCUDA(d_model=d_model, z_dim=z_dim, sphere_scale=True)
    recon_f32 = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims)
    next_f32 = AsymmetricNextClauseHeadCUDA(z_dim=z_dim)
    embs_f32 = [e.float() for e in embs_fp16]
    trip_f32 = tuple([e.float() for e in grp] for grp in trip_fp16)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        loss_bf16, _, _ = compute_god_manifold_loss(
            fuser=fuser_f32,
            god_encoder=god_f32,
            recon_heads=recon_f32,
            teacher_embs=embs_f32,
            next_clause_head=next_f32,
            triplet_teacher_embs=trip_f32,
            manifold_queue=queue_fp16,
        )
        health_bf16 = evaluate_god_manifold_health(
            fuser=fuser_f32,
            god_encoder=god_f32,
            recon_heads=recon_f32,
            teacher_embs=embs_f32,
            next_clause_head=next_f32,
            triplet_teacher_embs=trip_f32,
            z_eval_pool=queue_fp16.get(),
        )
    assert torch.isfinite(loss_bf16), f"Non-finite BF16 autocast loss: {loss_bf16}"
    loss_bf16.backward()
    for k, v in health_bf16.items():
        assert math.isfinite(v), f"Non-finite BF16 health metric {k}={v}"

    print(
        f"  [OK] FP16 Half loss={metrics_fp16['total_loss']:.4f} & BF16 autocast loss={loss_bf16.item():.4f} "
        f"verified overflow-free at z_dim={z_dim}."
    )


if __name__ == "__main__":
    test_components_and_backward_pass()
    test_contiguous_triplet_sampler()
    test_amp_fp16_and_bf16_overflow_safety()
    test_150_step_synthetic_manifold_convergence()
    print("\n✅ ALL PHASE 0 V3 ISOTROPIC GOD MANIFOLD TESTS PASSED!")
