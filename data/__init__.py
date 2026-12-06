"""Budgie 2's training data, made from Budgie 1's tokenized corpus (docs/data.md).

    budgie1      Budgie 1's format: special ids, the bytes of its tokens, document bounds (its data is only read)
    encoding     Budgie 2's side: the trimmed Qwen tokenizer with a fixed policy for special-token text, and the
                 piece encoder that carries a per-character loss mask onto the new tokens
    chat         Budgie 1 chats parsed back into messages and rendered in Qwen3.5's chat template
    convert      one Budgie 1 document (ids + mask) -> one Budgie 2 document
    retokenize   the whole conversion: every tree Budgie 1's trainer reads, resumable, parallel (a script)
    verify       samples converted documents and checks them against the originals (a script)
    fim          fill-in-the-middle at draw time, with Qwen's sentinels
    stages       the data-driven stage table (category mixes by tokens)
    pools        read-once window pools of a stage over the new tree (a script)
    reader       reads a stage pool's windows in order, for the trainer

Nothing here imports torch or the model, so the scripts start fast and their worker processes stay small.
"""
