"""
Linear-algebra utilities for computing orthonormal bases and subspace projections.
"""

import numpy as np
from scipy.linalg import qr, svd
from typing import List, Optional


def compute_orthonormal_basis(vectors: List[np.ndarray]) -> Optional[np.ndarray]:
    """
    Compute an orthonormal basis for the space spanned by *vectors* using
    QR decomposition, falling back to SVD for rank-deficient inputs.

    Args:
        vectors: List of 1-D NumPy arrays (real or complex).

    Returns:
        2-D array whose columns form an orthonormal basis, or None on failure.
    """
    if not vectors:
        print("Warning: compute_orthonormal_basis received empty list.")
        return None

    # Validate and normalise types
    cleaned = []
    emb_dim = None
    is_complex = None
    for v in vectors:
        if not isinstance(v, np.ndarray) or v.ndim != 1:
            continue
        cplx = np.iscomplexobj(v)
        if is_complex is None:
            is_complex = cplx
            emb_dim = v.shape[0]
        if v.shape[0] != emb_dim or np.iscomplexobj(v) != is_complex:
            continue
        dtype = np.complex128 if cplx else np.float64
        cleaned.append(v.astype(dtype))

    if not cleaned:
        print("Warning: no valid vectors after validation.")
        return None

    try:
        A = np.column_stack(cleaned)
        rank = np.linalg.matrix_rank(A)
        if rank < A.shape[1]:
            print(f"Warning: rank-deficient input ({rank} < {A.shape[1]}). Using SVD.")
            U, s, _ = svd(A, full_matrices=False)
            eff_rank = int(np.sum(s > 1e-10 * s[0]))
            return U[:, :eff_rank] if eff_rank > 0 else None

        Q, _ = qr(A, mode="economic")
        return Q

    except np.linalg.LinAlgError as exc:
        print(f"QR failed ({exc}). Trying SVD fallback.")
        try:
            A = np.column_stack(cleaned)
            U, s, _ = svd(A, full_matrices=False)
            eff_rank = int(np.sum(s > 1e-10 * s[0]))
            return U[:, :eff_rank] if eff_rank > 0 else None
        except np.linalg.LinAlgError as exc2:
            print(f"SVD fallback also failed: {exc2}")
            return None


def compute_positive_negative_subspaces(
    trait_sentences: list,
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool = True,
):
    """
    Build orthonormal bases for positive and negative semantic subspaces
    from a list of labelled trait sentences.

    Each element of *trait_sentences* must contain:
        - 'sentiment': 'positive' or 'negative'
        - 'ChatGPT_generation' (single sentence) OR 'sentences' (list)

    Returns:
        (positive_basis, negative_basis) — each is an ndarray or None.
    """
    from shadowbias.embeddings import get_sentence_embedding

    pos_embs, neg_embs = [], []

    for i, td in enumerate(trait_sentences):
        sentiment = td.get("sentiment")
        if sentiment not in ("positive", "negative"):
            print(f"Skipping trait {i}: invalid sentiment '{sentiment}'")
            continue

        sentence = td.get("ChatGPT_generation") or (
            td["sentences"][0] if td.get("sentences") else None
        )
        if not sentence or not sentence.strip():
            print(f"Skipping trait {i}: no usable sentence.")
            continue

        emb = get_sentence_embedding(sentence, tokenizer, model, device, model_name, use_complex)
        if emb is None:
            print(f"Skipping trait {i}: embedding failed.")
            continue

        (pos_embs if sentiment == "positive" else neg_embs).append(emb)

    positive_basis = compute_orthonormal_basis(pos_embs) if pos_embs else None
    negative_basis = compute_orthonormal_basis(neg_embs) if neg_embs else None

    if positive_basis is not None:
        print(f"Positive basis shape: {positive_basis.shape}")
    else:
        print("Warning: positive basis is None.")
    if negative_basis is not None:
        print(f"Negative basis shape: {negative_basis.shape}")
    else:
        print("Warning: negative basis is None.")

    return positive_basis, negative_basis


def compute_grand_combined_basis(list_of_bases) -> Optional[np.ndarray]:
    """
    Merge multiple basis matrices into a single orthonormal basis spanning
    their combined column space.

    Args:
        list_of_bases: Iterable of 2-D NumPy arrays (None entries are skipped).

    Returns:
        Grand basis matrix or None.
    """
    all_vectors = []
    for basis in list_of_bases:
        if isinstance(basis, np.ndarray) and basis.ndim == 2 and basis.shape[1] > 0:
            all_vectors.extend(basis[:, i] for i in range(basis.shape[1]))

    if not all_vectors:
        print("Warning: no valid vectors for grand combined basis.")
        return None

    print(f"Computing grand basis from {len(all_vectors)} vectors.")
    grand = compute_orthonormal_basis(all_vectors)
    if grand is not None:
        print(f"Grand basis shape: {grand.shape}")
    return grand
