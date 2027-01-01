"""SGLang's pool of pages for a worker without a GPU.

With ``--page-size`` above one SGLang hands out whole pages of slots, and each request gets
slots that follow each other within a page. Its allocator works the slots out with a kernel
that runs on a GPU. The simulated worker has none, so it takes the plain form of the same
arithmetic, which SGLang keeps beside the kernel. Which pages a request gets does not change:
they are always the first ones of the free list.
"""

from __future__ import annotations

from typing import Any

__all__ = ["paged_allocator"]


def paged_allocator(*, size: int, page_size: int, dtype: Any, device: str, kvcache: Any) -> Any:
    """Return an allocator for ``size`` slots in pages of ``page_size``."""

    import torch
    from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator, alloc_extend_naive
    from sglang.srt.utils import get_num_new_pages

    class SimPagedAllocator(PagedTokenToKVPoolAllocator):
        """``PagedTokenToKVPoolAllocator`` without its two kernels."""

        def alloc_extend(
            self,
            prefix_lens: Any,
            prefix_lens_cpu: Any,
            seq_lens: Any,
            seq_lens_cpu: Any,
            last_loc: Any,
            extend_num_tokens: int,
            num_new_pages: int | None = None,
        ) -> Any:
            if num_new_pages is None:
                num_new_pages = get_num_new_pages(
                    seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
                )
            if num_new_pages > len(self.free_pages):
                return None
            slots = torch.empty((extend_num_tokens,), dtype=torch.int64, device=self.device)
            alloc_extend_naive(
                prefix_lens, seq_lens, last_loc, self.free_pages, slots, self.page_size, self.device
            )
            self.free_pages = self.free_pages[num_new_pages:]
            return slots

        def alloc_decode(self, seq_lens: Any, seq_lens_cpu: Any, last_loc: Any) -> Any:
            # a token after a full page starts a new one; any other one follows the last slot
            starts = seq_lens % self.page_size == 1
            needed = int(starts.sum())
            if needed > len(self.free_pages):
                return None
            slots = (last_loc + 1).to(torch.int64)
            slots[starts] = self.free_pages[:needed] * self.page_size
            self.free_pages = self.free_pages[needed:]
            return slots

    # the simulated worker never sorts what comes back: only prefill and decode engines do
    return SimPagedAllocator(size, page_size, dtype, device, kvcache, need_sort=False)
