# CLIP–GPT-2 Image Captioning

**Shakra Fidze and Tatenda Mwashaireni**  
IE 7615 | Generative Project | Milestone 4 | December 2026

## Project overview

We investigate whether a lightweight visual mapper can condition GPT-2 to generate useful image captions. The system uses a frozen CLIP ViT-B/32 encoder and a learned mapper that transforms 512-dimensional image features into ten 768-dimensional visual tokens. We compare mapper-only visual-prefix training, LoRA (rank 8), full GPT-2 fine-tuning, and cross-attention visual memory. We also compare greedy decoding, beam search, and nucleus sampling.

## Milestone progression

- **Milestone 1:** Dataset preprocessing, CLIP image embeddings, GPT-2 tokenization and five image/reference similarity tests (mean cosine similarity: 0.3227). These were not generated captions. The original notebook and report remain in the repository root.
- **Milestone 2:** Training the visual-prefix mapper and comparing three decoding strategies.
- **Milestone 3:** Comparing four model configurations and evaluating 19 settings on a fixed validation sample.
- **Milestone 4:** Final report, caption gallery, presentation, ethical reflection and consolidation of the recorded results.

## Data and experimental setup

- Flickr8k: 5,000 cleaned image-caption pairs, representing 3,888 images.
- Image-disjoint split: 4,041 training pairs and 959 validation pairs.
- Fixed evaluation sample: 100 validation images, evaluated across 19 settings (1,900 generated captions).
- Five training epochs, batch size 4, AdamW, seed 42; best validation checkpoint retained. CLIP is frozen in every configuration.
- Caption metrics: BLEU-1 through BLEU-4, METEOR, CIDEr and ROUGE-L.

## Recorded findings

| Configuration | CIDEr | BLEU-4 |
|---|---:|---:|
| Prefix, temperature 0.3 | 0.5773 | 0.1951 |
| Prefix, beam 8 | 0.5360 | 0.1906 |
| Prefix, beam 4 | 0.5181 | 0.1801 |
| Cross-attention, beam 4 | 0.5103 | 0.1657 |
| LoRA, beam 4 | 0.4798 | 0.1772 |
| Full fine-tuning, beam 4 | 0.4084 | 0.1535 |

Temperature 0.3 achieved the highest observed CIDEr and BLEU-4. The prefix model used about 93.7% fewer trainable caption-model parameters than full fine-tuning (8.40 million vs. 132.84 million). Full fine-tuning obtained the lowest validation loss (2.6969), but not the highest caption scores. No single decoding setting led every metric.

![Temperature sensitivity](results/temperature.png)

## Repository structure

```text
README.md
[Existing Milestone 1 report and notebook]
.gitignore
notebooks/
    Milestone2.ipynb
    Milestone3_Evaluation.ipynb
results/
    metrics.csv
    captions.csv
    training.csv
    budgets.csv
    decoding.png
    temperature.png
    beam.png
    injection.png
    finetuning.png
verify_results.py
```

- [Milestone 2 notebook](notebooks/Milestone2.ipynb): original prefix training workflow.
- [Milestone 3 notebook](notebooks/Milestone3_Evaluation.ipynb): preprocessing, model variants, training, evaluation and result export.
- [Metrics](results/metrics.csv): all 19 settings; [captions](results/captions.csv): generated captions and cleaned references; [training](results/training.csv): epoch-level losses; [budgets](results/budgets.csv): parameter counts, recorded training/checkpoint time and checkpoint-reuse flags.
- The plots are exports from the completed experiment. Milestone 4 consolidates these results rather than introducing a new training run.

## Reproduce the evaluation

1. Download `notebooks/Milestone3_Evaluation.ipynb` and upload it into Google Colab (File > Upload notebook).
2. Select a GPU runtime (Runtime > Change runtime type > T4 GPU or another suitable GPU).
3. Run the dependency-installation cell, then the remaining cells in order. The notebook installs the required packages (including transformers 4.48.3 and peft 0.14.0) and obtains Flickr8k through KaggleHub. Internet access and any required dataset access are needed.
4. Leave `/content/best_prefix_mapper.pt` absent to reproduce the reported retraining protocol. The optional checkpoint-reuse branch was not used in the recorded run.
5. The notebook caches CLIP features, trains the four models, generates captions and exports CSV files, plots, gallery images and a results archive. Outputs are saved to `/content/milestone3_outputs` in Colab.

Exact numerical agreement is not guaranteed across different hardware, library versions or dataset revisions. To check the existing CSV exports without training, download the repository and run `python verify_results.py` from its root (Python 3, standard library only).

## Limitations and ethical considerations

Caption scores measure agreement with references rather than factual visual accuracy. Examples include rugby described as soccer, invented objects, and a missed dog in a kayak. Errors matter especially in accessibility applications. Human review, correction mechanisms, privacy, consent and dataset bias should be considered before deployment. We used a single seed, validation rather than an independent test set, different learning rates and parameter budgets, and a small qualitative sample. Future work should use an independent test set, multiple seeds, matched optimization budgets and structured human evaluation.

## Submission and data availability

The final report, updated presentation, side-by-side caption gallery, executed notebook and recorded demonstration are submitted separately through Canvas. The repository contains the available source notebooks and numerical/graphical results. The original Milestone 1 notebook and report are retained in the repository root; preprocessing is also implemented in the Milestone 3 notebook. Model checkpoints and raw images are not included; checkpoints can be regenerated using the notebook. Notebook outputs and widget metadata were removed from repository copies to avoid distributing embedded photos. Dataset references and identifiers in the CSVs originate from Flickr8k; review the dataset and image redistribution terms before uploading these materials to a public repository. If redistribution is not permitted, keep the affected files in the course submission only. No dataset or model license is granted by this repository.

## References

- Hodosh et al. (2013), Framing Image Description as a Ranking Task.
- Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision.
- Radford et al. (2019), Language Models are Unsupervised Multitask Learners.
- Mokady et al. (2021), ClipCap: CLIP Prefix for Image Captioning.
- Hu et al. (2022), LoRA: Low-Rank Adaptation of Large Language Models.
- Papineni et al. (2002), BLEU; Banerjee and Lavie (2005), METEOR; Vedantam et al. (2015), CIDEr; Lin (2004), ROUGE.
