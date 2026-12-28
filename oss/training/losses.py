"""Per-document student CE and paired text-teacher losses."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F


def compute_student_only_packed_ce_loss(
    norm_S: torch.Tensor,  # [1, T_S, 2048] bf16
    pk: Dict[str, Any],
    lm_head_L: torch.Tensor,  # [248320, 2048] bf16 (frozen)
    *,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Full-Vocab (`248,320`) Analytic Per-Doc Normalized Cross-Entropy Loss on `norm_S` ONLY
    (`0` Teacher FLOPs, `0` saved `[T, 248320]` graph!)."""
    dev = norm_S.device
    hS = norm_S.reshape(-1, norm_S.shape[-1])
    n_docs = int(pk["n_docs"])

    kl_s = pk["kl_s"].to(dev, non_blocking=True)
    kl_gt = pk["kl_gt"].to(dev, non_blocking=True)
    kl_w = pk["kl_w"].to(dev, non_blocking=True)
    kl_d = pk["kl_d"].to(dev, non_blocking=True)
    n_tok = int(kl_s.numel())
    if n_tok == 0:
        z = hS.sum() * 0.0
        return z, {"ce": 0.0, "tok_acc": 0.0, "n_tokens": 0.0}

    valid = kl_gt >= 0
    valid_f = valid.to(torch.float32)
    eff_w = kl_w * valid_f
    doc_den = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_den.scatter_add_(0, kl_d, eff_w)
    act_d = doc_den > 0.0
    n_act = float(act_d.sum().item())
    if n_act <= 0.0:
        z = hS.sum() * 0.0
        return z, {"ce": 0.0, "tok_acc": 0.0, "n_tokens": 0.0}

    hs_k = hS.index_select(0, kl_s)
    need_grad = bool(torch.is_grad_enabled() and hs_k.requires_grad)
    inv_doc_den = torch.where(act_d, 1.0 / (doc_den.clamp_min(1e-12) * n_act), torch.zeros_like(doc_den))
    tok_alpha = eff_w * inv_doc_den.index_select(0, kl_d)
    grad_hs_k = torch.zeros_like(hs_k, dtype=torch.float32) if need_grad else None
    doc_ce_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)

    eff_chunk = min(int(chunk_size), 1024)
    n_match = 0
    n_valid_tot = max(1, int(valid.sum().item()))

    with torch.no_grad():
        for s in range(0, n_tok, eff_chunk):
            e = min(n_tok, s + eff_chunk)
            hc_s = hs_k[s:e].detach().to(lm_head_L.dtype)
            logits = F.linear(hc_s, lm_head_L).float()
            log_p = F.log_softmax(logits, dim=-1)
            gt_c = kl_gt[s:e]
            v_c = valid[s:e]
            v_cf = valid_f[s:e]
            gt_safe = gt_c.clamp_min(0)
            pred = logits.argmax(dim=-1)
            n_match += int(((pred == gt_safe) & v_c).sum().item())
            ce_vec = -log_p.gather(1, gt_safe.unsqueeze(1)).squeeze(1) * v_cf
            doc_ce_num.scatter_add_(0, kl_d[s:e], ce_vec * kl_w[s:e])

            if need_grad and grad_hs_k is not None:
                p = log_p.exp()
                p.scatter_add_(
                    1, gt_safe.unsqueeze(1), -torch.ones_like(gt_safe, dtype=torch.float32).unsqueeze(1)
                )
                p.mul_(tok_alpha[s:e].unsqueeze(-1))
                grad_hs_k[s:e] = torch.matmul(p.to(lm_head_L.dtype), lm_head_L).float()
                del p
            del logits, log_p

    ce_loss_val = (doc_ce_num[act_d] / doc_den[act_d]).mean()
    if need_grad and grad_hs_k is not None:
        surr = (hs_k.float() * grad_hs_k).sum()
        loss = ce_loss_val.detach() + (surr - surr.detach())
    else:
        loss = ce_loss_val
    return loss, {
        "ce": float(ce_loss_val.detach().item()),
        "tok_acc": float(n_match) / float(n_valid_tot),
        "n_tokens": float(n_valid_tot),
    }


def compute_paired_teacher_distill_loss(
    norm_S: torch.Tensor,  # [1, T_S, 5120] bf16 (differentiable Student)
    norm_T: torch.Tensor,  # [1, T_T, 5120] bf16 (frozen Pure-Text Teacher)
    pk: Dict[str, Any],
    lm_head: torch.Tensor,
    *,
    w_kl: float = 1.0,
    w_asst_hid: float = 0.5,
    w_anchor_hid: float = 1.0,
    w_ce: float = 0.0,
    kl_temp: float = 1.0,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Full-Vocab Forward-KL + Post-Audio Anchor & Assistant Hidden-State Alignment (per-doc normalized)."""
    dev = norm_S.device
    hS = norm_S.reshape(-1, norm_S.shape[-1])
    hT = norm_T.detach().reshape(-1, norm_T.shape[-1])
    n_docs = int(pk["n_docs"])

    anc_t = pk["anchor_t"].to(dev, non_blocking=True)
    anc_s = pk["anchor_s"].to(dev, non_blocking=True)
    anc_w = pk["anchor_w"].to(dev, non_blocking=True)
    anc_d = pk["anchor_d"].to(dev, non_blocking=True)

    anc_loss = hS.sum() * 0.0
    anc_cos_mean = 0.0
    if anc_t.numel() > 0 and w_anchor_hid > 0.0:
        hs_a = hS.index_select(0, anc_s).float()
        ht_a = hT.index_select(0, anc_t).float()
        cos_a = F.cosine_similarity(hs_a, ht_a, dim=-1, eps=1e-6)
        sl1_a = F.smooth_l1_loss(hs_a, ht_a, reduction="none", beta=1.0).mean(dim=-1)
        vec_a = (1.0 - cos_a) + 0.15 * sl1_a
        a_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
        a_den = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
        a_num.scatter_add_(0, anc_d, vec_a * anc_w)
        a_den.scatter_add_(0, anc_d, anc_w)
        act_a = a_den > 0.0
        if bool(act_a.any().item()):
            anc_loss = (a_num[act_a] / a_den[act_a]).mean()
            anc_cos_mean = float(cos_a.detach().mean().item())

    kl_t = pk["kl_t"].to(dev, non_blocking=True)
    kl_s = pk["kl_s"].to(dev, non_blocking=True)
    kl_w = pk["kl_w"].to(dev, non_blocking=True)
    kl_d = pk["kl_d"].to(dev, non_blocking=True)
    kl_gt = pk["kl_gt"].to(dev, non_blocking=True)

    n_kl = int(kl_t.numel())
    if n_kl == 0:
        total = w_anchor_hid * anc_loss
        return total, {
            "loss": float(total.detach().item()),
            "kl": 0.0,
            "anc_hid": float(anc_loss.detach().item()),
            "anc_cos": anc_cos_mean,
            "asst_cos": 0.0,
            "teacher_acc": 0.0,
            "gt_ce": 0.0,
            "n_kl_tokens": 0.0,
        }

    hs_k = hS.index_select(0, kl_s)
    ht_k = hT.index_select(0, kl_t)

    # Assistant hidden-state cosine + smooth-l1
    hs_kf = hs_k.float()
    ht_kf = ht_k.float()
    cos_k = F.cosine_similarity(hs_kf, ht_kf, dim=-1, eps=1e-6)
    sl1_k = F.smooth_l1_loss(hs_kf, ht_kf, reduction="none", beta=1.0).mean(dim=-1)
    asst_hid_vec = (1.0 - cos_k) + 0.10 * sl1_k
    asst_cos_mean = float(cos_k.detach().mean().item())

    doc_kl_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_hid_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_ce_num = torch.zeros((n_docs,), device=dev, dtype=torch.float32)
    doc_den = torch.zeros((n_docs,), device=dev, dtype=torch.float32)

    doc_hid_num.scatter_add_(0, kl_d, asst_hid_vec * kl_w)
    doc_den.scatter_add_(0, kl_d, kl_w)

    act_d = doc_den > 0.0
    n_act_f = float(act_d.sum().item())
    if n_act_f <= 0.0:
        total = w_anchor_hid * anc_loss
        return total, {
            "loss": float(total.detach().item()),
            "kl": 0.0,
            "anc_hid": float(anc_loss.detach().item()),
            "anc_cos": anc_cos_mean,
            "asst_cos": asst_cos_mean,
            "teacher_acc": 0.0,
            "gt_ce": 0.0,
            "n_kl_tokens": float(n_kl),
        }

    need_grad = bool(torch.is_grad_enabled() and hs_k.requires_grad and (w_kl > 0.0 or w_ce > 0.0))
    inv_doc_den = torch.where(
        act_d, 1.0 / (doc_den.clamp_min(1e-12) * n_act_f), torch.zeros_like(doc_den)
    )
    tok_alpha = kl_w * inv_doc_den.index_select(0, kl_d)  # [n_kl] fp32
    grad_hs_k = torch.zeros_like(hs_k, dtype=torch.float32) if need_grad else None

    inv_temp = 1.0 / max(1e-4, float(kl_temp))
    temp_f = float(kl_temp)
    temp_sq = temp_f * temp_f
    eff_chunk = min(int(chunk_size), 1024)
    teacher_match = 0
    ce_sum = 0.0

    with torch.no_grad():
        for s in range(0, n_kl, eff_chunk):
            e = min(n_kl, s + eff_chunk)
            hc_s = hs_k[s:e].detach().to(lm_head.dtype)
            logits_s = F.linear(hc_s, lm_head).float()
            log_ps = F.log_softmax(logits_s * inv_temp, dim=-1)

            hc_t = ht_k[s:e].detach().to(lm_head.dtype)
            logits_t = F.linear(hc_t, lm_head).float()
            log_pt = F.log_softmax(logits_t * inv_temp, dim=-1)
            pt = log_pt.exp()
            ent_t = -(pt * log_pt).sum(dim=-1)
            pred_t = logits_t.argmax(dim=-1)
            pred_s = logits_s.argmax(dim=-1)
            teacher_match += int((pred_s == pred_t).sum().item())
            del logits_t, log_pt

            # Forward KL: sum_v p_t(v) * (log p_t(v) - log p_s(v))
            ce_ts = -(pt * log_ps).sum(dim=-1)
            raw_kl = ce_ts - ent_t
            kl_vec = raw_kl.clamp_min(0.0) * temp_sq

            wc = kl_w[s:e]
            dc = kl_d[s:e]
            doc_kl_num.scatter_add_(0, dc, kl_vec * wc)

            gt_c = kl_gt[s:e]
            valid_ce = gt_c >= 0
            gt_safe = gt_c.clamp_min(0)
            if abs(temp_f - 1.0) < 1e-6:
                log_ps_raw = log_ps
            else:
                log_ps_raw = F.log_softmax(logits_s, dim=-1)
            valid_ce_f = valid_ce.to(torch.float32)
            ce_vec = -log_ps_raw.gather(1, gt_safe.unsqueeze(1)).squeeze(1) * valid_ce_f
            ce_sum += float(ce_vec.sum().item())
            if w_ce > 0.0:
                doc_ce_num.scatter_add_(0, dc, ce_vec * wc)

            if need_grad and grad_hs_k is not None:
                ps = log_ps.exp()
                d_z = torch.zeros_like(ps)
                if w_kl > 0.0:
                    pos_m = (raw_kl > 0.0).to(torch.float32).unsqueeze(-1)
                    d_z.add_((ps - pt) * (float(w_kl) * temp_f) * pos_m)
                if w_ce > 0.0 and bool(valid_ce.any().item()):
                    ps_raw = ps if abs(temp_f - 1.0) < 1e-6 else log_ps_raw.exp()
                    ce_scale_col = valid_ce_f.unsqueeze(1) * float(w_ce)
                    d_z.addcmul_(ps_raw, ce_scale_col)
                    d_z.scatter_add_(
                        1,
                        gt_safe.unsqueeze(1),
                        -ce_scale_col,
                    )
                d_z.mul_(tok_alpha[s:e].unsqueeze(-1))
                # Shard-friendly matmul `[chunk, V] @ [V, d_L]` in lm_head dtype -> Zero saved vocab graph!
                grad_hs_k[s:e] = torch.matmul(d_z.to(lm_head.dtype), lm_head).float()
                del ps, d_z
            del pt, logits_s, log_ps, log_ps_raw

    kl_loss_val = (doc_kl_num[act_d] / doc_den[act_d]).mean()
    asst_hid_loss = (doc_hid_num[act_d] / doc_den[act_d]).mean()
    ce_loss_val = (doc_ce_num[act_d] / doc_den[act_d]).mean() if w_ce > 0.0 else (hS.sum() * 0.0)

    if need_grad and grad_hs_k is not None:
        surrogate = (hs_k.float() * grad_hs_k).sum()
        vocab_term = (w_kl * kl_loss_val + w_ce * ce_loss_val).detach() + (surrogate - surrogate.detach())
    else:
        vocab_term = w_kl * kl_loss_val + w_ce * ce_loss_val

    total_loss = vocab_term + w_asst_hid * asst_hid_loss + w_anchor_hid * anc_loss
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "kl": float(kl_loss_val.detach().item()),
        "anc_hid": float(anc_loss.detach().item()),
        "anc_cos": anc_cos_mean,
        "asst_cos": asst_cos_mean,
        "teacher_acc": float(teacher_match) / float(n_kl),
        "gt_ce": ce_sum / float(n_kl),
        "n_kl_tokens": float(n_kl),
    }
