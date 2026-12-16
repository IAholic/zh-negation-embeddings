# 训练无关否定修正：结果汇总

由 scripts/summarize_correction.py 从 results/correction/correction_results.json 生成。
环境：{"seed": 20261215, "n_boot": 10000, "lambdas": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0], "reweights": [1.0, 2.0, 3.0, 5.0, 8.0], "numpy": "2.5.5", "platform": "Linux-6.12.115+-x86_64-with-glibc2.41", "seconds": 72.2, "note": "仓库内无普通中文检索语料；副作用用 cos(anchor,paraphrase) 与批内改写检索近似。", "onnxruntime": "1.32.0", "tokenizers": "0.23.3"}

主报告交叉协议（估方向与选 λ 的集合 ≠ 报告评测集合）：

1. **fit_templates → eval reviewed**：用自建模板的 (肯定, 否定) 对估计方向，在模板上选 λ，在审核子集上报告。
2. **fit_unreviewed → eval reviewed**：用未进入审核的 361 条候选估计方向并选 λ，在审核子集上报告（更干净的交叉）。
3. **fit_reviewed / fit_unreviewed → eval templates**：看模板与「并非」切片是否改善。

方法：`baseline` 无修正；`add_neg` 仅对含否定线索的句子加 λd；`bipolar` 含线索 +λd、否则 −λd；`project_out` 去掉沿 d 的分量。
副作用：仓库内没有普通中文检索语料，用 cos(anchor, paraphrase) 与批内改写检索（每个 anchor 在全部 paraphrase 中找自己的那条）近似。

## 与多模型对比结果核对（无修正）

| 数据 | 系统 | 多模型对比 acc_anchor | 本次 | 多模型对比 acc_para | 本次 | 一致 |
|---|---|---|---|---|---|---|
| zh_templates | bge-small-zh | 0.7288 | 0.7288 | 0.9407 | 0.9407 | 是 |
| zh_negminpairs_reviewed | bge-small-zh | 0.8505 | 0.8505 | 0.0561 | 0.0561 | 是 |
| zh_templates | bge-base-zh | 0.9576 | 0.9576 | 0.9746 | 0.9746 | 是 |
| zh_negminpairs_reviewed | bge-base-zh | 0.9346 | 0.9346 | 0.2523 | 0.2523 | 是 |
| zh_templates | multilingual-e5-small | 0.7288 | 0.7288 | 0.9407 | 0.9407 | 是 |
| zh_negminpairs_reviewed | multilingual-e5-small | 0.8318 | 0.8318 | 0.0374 | 0.0374 | 是 |
| zh_templates | multilingual-minilm | 0.9661 | 0.9661 | 0.9661 | 0.9661 | 是 |
| zh_negminpairs_reviewed | multilingual-minilm | 0.8692 | 0.8692 | 0.6168 | 0.6168 | 是 |

## 否定线索覆盖率

| 数据 | n | negative 含线索 | paraphrase 含线索 | anchor 含线索 |
|---|---|---|---|---|
| zh_templates | 118 | 1.000 | 0.051 | 0.000 |
| zh_negminpairs_reviewed | 107 | 0.748 | 0.308 | 0.271 |
| zh_negminpairs_all_candidates | 468 | 0.712 | 0.361 | 0.284 |

## bge-small-zh：模板估方向 → 审核子集

估计对数量 n_pairs=236；差分与 d 的平均对齐余弦=0.718；修正前 mean cos(pos,neg)=0.879。
在估计集上选的 λ：{"add_neg": {"lambda": 0.5, "tune_acc_anchor": 0.9576271186440678, "tune_acc_para": 0.9491525423728814}, "bipolar": {"lambda": 0.25, "tune_acc_anchor": 0.9576271186440678, "tune_acc_para": 0.9491525423728814}}

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.850 | 0.056 | 0.717 | 0.883 | 0.860 | 0.907 | — | — |
| add_neg | 0.5 | 0.804 | 0.589 | 0.705 | 0.690 | 0.785 | 0.837 | -0.047 [-0.112, +0.019] | +0.533 [+0.439, +0.626] |
| bipolar | 0.25 | 0.813 | 0.692 | 0.708 | 0.654 | 0.766 | 0.816 | -0.037 [-0.103, +0.028] | +0.636 [+0.542, +0.729] |
| project_out | — | 0.757 | 0.000 | 0.719 | 0.945 | 0.869 | 0.911 | -0.093 [-0.178, -0.009] | -0.056 [-0.103, -0.019] |

## bge-small-zh：未审核候选估方向 → 审核子集

估计对数量 n_pairs=361；差分与 d 的平均对齐余弦=0.267；修正前 mean cos(pos,neg)=0.909。
在估计集上选的 λ：{"add_neg": {"lambda": 3.0, "tune_acc_anchor": 0.6925207756232687, "tune_acc_para": 0.6592797783933518}, "bipolar": {"lambda": 1.0, "tune_acc_anchor": 0.6897506925207756, "tune_acc_para": 0.667590027700831}}

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.850 | 0.056 | 0.717 | 0.883 | 0.860 | 0.907 | — | — |
| add_neg | 3.0 | 0.794 | 0.813 | 0.632 | 0.159 | 0.701 | 0.729 | -0.056 [-0.121, +0.009] | +0.757 [+0.673, +0.832] |
| bipolar | 1.0 | 0.794 | 0.813 | 0.636 | -0.134 | 0.701 | 0.729 | -0.056 [-0.121, +0.009] | +0.757 [+0.673, +0.832] |
| project_out | — | 0.748 | 0.000 | 0.718 | 0.948 | 0.869 | 0.912 | -0.103 [-0.178, -0.028] | -0.056 [-0.103, -0.019] |

## bge-small-zh：未审核候选估方向 → 自建模板（含并非）

估计对数量 n_pairs=361；差分与 d 的平均对齐余弦=0.267；修正前 mean cos(pos,neg)=0.909。
在估计集上选的 λ：{"add_neg": {"lambda": 3.0, "tune_acc_anchor": 0.6925207756232687, "tune_acc_para": 0.6592797783933518}, "bipolar": {"lambda": 1.0, "tune_acc_anchor": 0.6897506925207756, "tune_acc_para": 0.667590027700831}}

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para | | 并非 acc_anchor |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.729 | 0.941 | 0.916 | 0.813 | 1.000 | 1.000 | — | — | 0.167（n=12） |
| add_neg | 3.0 | 0.949 | 0.949 | 0.881 | 0.130 | 0.949 | 0.950 | +0.220 [+0.144, +0.297] | +0.008 [-0.017, +0.042] | 0.917（n=12） |
| bipolar | 1.0 | 0.958 | 0.949 | 0.908 | -0.166 | 0.949 | 0.950 | +0.229 [+0.153, +0.305] | +0.008 [-0.017, +0.042] | 0.917（n=12） |
| project_out | — | 0.424 | 0.932 | 0.916 | 0.870 | 1.000 | 1.000 | -0.305 [-0.390, -0.220] | -0.008 [-0.042, +0.017] | 0.167（n=12） |

## bge-base-zh：未审核候选估方向 → 审核子集

估计对数量 n_pairs=361；差分与 d 的平均对齐余弦=0.235；修正前 mean cos(pos,neg)=0.833。
在估计集上选的 λ：{"add_neg": {"lambda": 3.0, "tune_acc_anchor": 0.6786703601108033, "tune_acc_para": 0.667590027700831}, "bipolar": {"lambda": 1.0, "tune_acc_anchor": 0.6842105263157895, "tune_acc_para": 0.6897506925207756}}

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.935 | 0.252 | 0.704 | 0.791 | 0.907 | 0.941 | — | — |
| add_neg | 3.0 | 0.794 | 0.850 | 0.619 | 0.085 | 0.738 | 0.755 | -0.140 [-0.224, -0.056] | +0.598 [+0.505, +0.692] |
| bipolar | 1.0 | 0.794 | 0.869 | 0.636 | -0.174 | 0.738 | 0.756 | -0.140 [-0.224, -0.056] | +0.617 [+0.523, +0.710] |
| project_out | — | 0.860 | 0.075 | 0.699 | 0.863 | 0.897 | 0.936 | -0.075 [-0.131, -0.019] | -0.178 [-0.252, -0.112] |

## multilingual-e5-small：未审核候选估方向 → 审核子集

估计对数量 n_pairs=361；差分与 d 的平均对齐余弦=0.232；修正前 mean cos(pos,neg)=0.981。
在估计集上选的 λ：{"add_neg": {"lambda": 3.0, "tune_acc_anchor": 0.6897506925207756, "tune_acc_para": 0.6731301939058172}, "bipolar": {"lambda": 1.0, "tune_acc_anchor": 0.6897506925207756, "tune_acc_para": 0.6980609418282548}}

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.832 | 0.037 | 0.925 | 0.977 | 0.907 | 0.945 | — | — |
| add_neg | 3.0 | 0.785 | 0.813 | 0.798 | 0.322 | 0.729 | 0.750 | -0.047 [-0.140, +0.037] | +0.776 [+0.692, +0.850] |
| bipolar | 1.0 | 0.785 | 0.869 | 0.735 | -0.016 | 0.720 | 0.745 | -0.047 [-0.140, +0.037] | +0.832 [+0.757, +0.897] |
| project_out | — | 0.589 | 0.000 | 0.926 | 0.988 | 0.907 | 0.944 | -0.243 [-0.346, -0.150] | -0.037 [-0.075, -0.009] |

## multilingual-minilm：模板估方向 → 审核子集

估计对数量 n_pairs=236；差分与 d 的平均对齐余弦=0.611；修正前 mean cos(pos,neg)=0.623。
在估计集上选的 λ：{"add_neg": {"lambda": 0.25, "tune_acc_anchor": 0.9830508474576272, "tune_acc_para": 0.9576271186440678}, "bipolar": {"lambda": 0.25, "tune_acc_anchor": 0.9745762711864406, "tune_acc_para": 0.9576271186440678}}

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.869 | 0.617 | 0.680 | 0.662 | 0.897 | 0.938 | — | — |
| add_neg | 0.25 | 0.879 | 0.720 | 0.679 | 0.569 | 0.888 | 0.932 | +0.009 [-0.028, +0.047] | +0.103 [+0.047, +0.168] |
| bipolar | 0.25 | 0.879 | 0.869 | 0.679 | 0.425 | 0.879 | 0.921 | +0.009 [-0.037, +0.056] | +0.252 [+0.178, +0.336] |
| project_out | — | 0.850 | 0.364 | 0.677 | 0.775 | 0.888 | 0.933 | -0.019 [-0.075, +0.028] | -0.252 [-0.336, -0.168] |

## bge-small-zh：fit_unreviewed → reviewed 的 λ 网格

| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | Δ acc_para |
|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 0.850 | 0.056 | 0.717 | 0.883 | 0.860 | — |
| add_neg | 0.25 | 0.841 | 0.299 | 0.711 | 0.789 | 0.860 | +0.243 |
| add_neg | 0.5 | 0.804 | 0.607 | 0.701 | 0.681 | 0.776 | +0.551 |
| add_neg | 1.0 | 0.794 | 0.757 | 0.680 | 0.491 | 0.710 | +0.701 |
| add_neg | 1.5 | 0.794 | 0.794 | 0.662 | 0.357 | 0.701 | +0.738 |
| add_neg | 2.0 | 0.794 | 0.794 | 0.648 | 0.267 | 0.701 | +0.738 |
| add_neg | 3.0 | 0.794 | 0.813 | 0.632 | 0.159 | 0.701 | +0.757 |
| bipolar | 0.25 | 0.813 | 0.692 | 0.709 | 0.651 | 0.785 | +0.636 |
| bipolar | 0.5 | 0.794 | 0.794 | 0.687 | 0.355 | 0.692 | +0.738 |
| bipolar | 1.0 | 0.794 | 0.813 | 0.636 | -0.134 | 0.701 | +0.757 |
| bipolar | 1.5 | 0.794 | 0.794 | 0.603 | -0.419 | 0.701 | +0.738 |
| bipolar | 2.0 | 0.794 | 0.794 | 0.585 | -0.578 | 0.701 | +0.738 |
| bipolar | 3.0 | 0.794 | 0.766 | 0.568 | -0.728 | 0.701 | +0.710 |

## 否定词位置加权池化（探索；chosen 在同一评测集上按 acc_para 选取，偏乐观）

对 BGE，默认是 [CLS]；加权池化改为对 token 隐状态做加权平均，因此 w=1 也不等于默认 [CLS]。

| 模型 | 数据 | 设置 | 权重 | acc_anchor | acc_para | cos(a,p) | 批内 R@1 |
|---|---|---|---|---|---|---|---|
| bge-small-zh | zh_templates | default_pooling | 1.0 | 0.729 | 0.941 | 0.916 | 1.000 |
| bge-small-zh | zh_templates | neg_token_reweight | 8.0 | 0.898 | 0.966 | 0.895 | 0.992 |
| bge-small-zh | zh_negminpairs_reviewed | default_pooling | 1.0 | 0.850 | 0.056 | 0.717 | 0.860 |
| bge-small-zh | zh_negminpairs_reviewed | neg_token_reweight | 8.0 | 0.822 | 0.131 | 0.695 | 0.850 |
| bge-base-zh | zh_templates | default_pooling | 1.0 | 0.958 | 0.975 | 0.937 | 1.000 |
| bge-base-zh | zh_templates | neg_token_reweight | 5.0 | 0.975 | 0.983 | 0.929 | 1.000 |
| bge-base-zh | zh_negminpairs_reviewed | default_pooling | 1.0 | 0.935 | 0.252 | 0.704 | 0.907 |
| bge-base-zh | zh_negminpairs_reviewed | neg_token_reweight | 8.0 | 0.925 | 0.467 | 0.704 | 0.888 |
| multilingual-e5-small | zh_templates | default_pooling | 1.0 | 0.729 | 0.941 | 0.973 | 0.983 |
| multilingual-e5-small | zh_templates | neg_token_reweight | 8.0 | 0.898 | 0.958 | 0.967 | 0.983 |
| multilingual-e5-small | zh_negminpairs_reviewed | default_pooling | 1.0 | 0.832 | 0.037 | 0.925 | 0.907 |
| multilingual-e5-small | zh_negminpairs_reviewed | neg_token_reweight | 8.0 | 0.822 | 0.159 | 0.916 | 0.897 |
| multilingual-minilm | zh_templates | default_pooling | 1.0 | 0.966 | 0.966 | 0.924 | 0.992 |
| multilingual-minilm | zh_templates | neg_token_reweight | 8.0 | 0.983 | 0.992 | 0.914 | 0.992 |
| multilingual-minilm | zh_negminpairs_reviewed | default_pooling | 1.0 | 0.869 | 0.617 | 0.680 | 0.897 |
| multilingual-minilm | zh_negminpairs_reviewed | neg_token_reweight | 8.0 | 0.841 | 0.813 | 0.648 | 0.869 |

## 简要结论

1. 交叉协议下，否定方向修正能大幅抬高审核子集上的 acc_para（bge-small-zh 从 0.056 升到约 0.69–0.81），「并非」切片的 acc_anchor 也可从 0.167 升到 0.917。
2. project_out 会加重盲区，说明有用的是沿否定方向拉开，而不是抹掉该方向。
3. 副作用真实存在：批内改写 R@1 与 cos(anchor, paraphrase) 下降；λ 越大，否定诊断越好、普通相似度越差。
4. 否定词加权池化有帮助但弱于方向修正；审核子集上线索覆盖不全（negative 约 75%）会限制依赖线索的方法。
