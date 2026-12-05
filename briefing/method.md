# Method

Flex-KD (paper 2507.10155) transfers only the teacher's functionally relevant hidden directions, sized to the student's width.

1. **Unit selection** (Appendix D, Eqs. 6-7). For each training review, take the gradient of the summed teacher log-probabilities with respect to the teacher's last-layer hidden-state matrix. Take its absolute value and average it over the valid tokens. Averaging that over all training reviews gives the contribution vector Ĝ (width 768). The top-312 coordinates of Ĝ (312 = the student's width) form the teacher subspace E. This is computed once, from the frozen fine-tuned teacher.
2. **Correlation alignment** (Eqs. 8-9). Student hidden unit m is paired with teacher unit i_m ∈ E. Over the batch's valid last-layer token states (each unit mean-centred), C_mm is their correlation, and L_Flex-KD = Σ_{m=1..312} (1 − C_mm)². The loss is summed over units, as in Eq. 8.
3. **Objective** (Eq. 10). α·L_Flex-KD + β·L_logit + λ·L_CE with α = 0.5, β = 0, λ = 0.5 (the paper's IMDB setting).

**Training settings** (`method/flexkd_classification.py`, Appendix C.1):
- teacher `bert-base-uncased` and student `TinyBERT_General_4L_312D`;
- 3 epochs, batch 8, Adam with lr 5e-5 and linear decay, gradient clipping at 1.0;
- inputs truncated to 512 tokens; the epoch with the best development accuracy is kept;
- 3 student seeds.

**Baselines:**
- `student_ft`: cross-entropy only;
- `student_kd`: 0.5·CE + 0.5·logit KD at T = 2.

`scripts/reproduce.sh` reruns everything.
