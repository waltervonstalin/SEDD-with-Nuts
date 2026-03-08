import torch
from load_model import load_model
import sampling
import torch.nn.functional as F
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

count = 8
times = 1
while count !=0:
    device = torch.device('cuda')
    model, graph, noise = load_model("louaaron/sedd-medium", device)
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (1, 1024), 'nuts', 100, device=device, threshold=False, N=100, temp=0.00001
    )

    samples = sampling_fn(model)

    text_samples = tokenizer.batch_decode(samples)
    for i in text_samples:
        print(i)
        print("=================================================")

    eval_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    batches = samples.shape[0]
    total_perplexity = 0

    for i in range(batches):
        s = samples[i:(i + 1)]
        loss, logits = eval_model(s, labels=s)[:2]
        logits = logits.transpose(-1, -2)
        perplexity = F.cross_entropy(logits[..., :-1], s[..., 1:], reduction="none").mean(dim=-1).exp().mean()
        total_perplexity += perplexity

    total_perplexity /= batches
    print(f"Perplexity: {total_perplexity:.3f}.")
    print(f"The {times:.0f} times results")

    del model, eval_model, logits, loss
    count -= 1
    times += 1