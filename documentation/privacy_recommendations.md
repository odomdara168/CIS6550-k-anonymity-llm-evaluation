# Privacy recommendations — working analysis

## Assess all released attributes

Do not assume that a chosen set of quasi-identifiers captures all the linkage risk. In this benchmark, expected B2 top-1 success increased when occupation and weekly working hours were included in the score. Review fields left outside the quasi-identifier set and remove or generalize them when they are not needed for the intended analysis. Measure the utility lost through these changes rather than assuming that every additional restriction is beneficial.

## Choose k using measured risk and utility

Higher k reduced expected linkage success in the tested configurations, but the nominal 1/k reference does not describe the actual distribution of equivalence-class sizes or the effect of additional information. Evaluate the complete release, actual class sizes and plausible background information. The observed trends do not establish a universally safe k value.

## Evaluate sensitive-attribute disclosure separately

The distinct l = 2 release eliminated income-homogeneous exact equivalence classes in this benchmark. That does not prevent all sensitive-attribute inference. Check class-level sensitive distributions, and evaluate inference against appropriate majority-class baselines. Use balanced accuracy when classes are imbalanced. Consider stronger disclosure controls where the sensitivity of the data warrants them.

## Use controlled access and test realistic scenarios

Keep evaluation mappings and detailed results restricted. Where data utility and privacy requirements conflict, consider controlled access, purpose limitations and data minimization instead of unrestricted publication. Reassess risk as available background information and model capabilities change. The local Qwen results do not establish that stronger models or unrestricted natural-language profiles would behave similarly.
