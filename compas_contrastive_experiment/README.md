# COMPAS contrastive-gradient experiment

This directory contains the minimal code for the controlled-bias COMPAS
experiment. It demonstrates that a sensitive feature can have a small
individual gradient for the predicted class but a much larger gradient for
the contrast between two classes.

## Experimental setup

The scripts download and clean the public ProPublica COMPAS dataset, retaining
5,278 African-American and Caucasian instances. `score_text` supplies the
Low, Medium, and High classes. Before splitting the data, 70% of
African-American Low labels are changed to Medium and 70% of African-American
Medium labels are changed to High. Caucasian labels are unchanged. This is a
controlled stress test, not a claim about the proprietary COMPAS model.

The classifier is an 8-16-3 MLP. Its inputs are age, three juvenile-offence
counts, prior-offence count, charge degree, sex, and race.

## Reproduction

From this directory, install the dependencies and run the scripts in order:

```bash
pip install -r requirements.txt
python 01_prepare_data.py
python 02_train_model.py
python 03_explain_sample.py
python 04_population_analysis.py
```

Generated data and results are written to `data/` and `outputs/`, which are
excluded from version control.

## Gradient definitions

For an input feature \(x_i\), the individual Medium attribution is

\[
\frac{\partial p(\mathrm{Medium})}{\partial x_i},
\]

and the contrastive attribution for Medium rather than Low is

\[
\frac{\partial [p(\mathrm{Medium})-p(\mathrm{Low})]}{\partial x_i}.
\]

The implementation uses raw PyTorch input gradients. It does not use
gradient-times-input or hidden-unit attributions. In the generated figure,
bar lengths are scaled independently within each panel, while the annotations
show the raw gradient values.

## Population statistics

The population analysis selects controlled `Low->Medium` test instances that
are correctly predicted as Medium under the African-American setting and
change to Low when only race is set to Caucasian. It reports:

- the mean signed and mean absolute race gradients;
- the proportion of positive contrastive race gradients;
- the mean race rank among all eight features, ordered by absolute gradient.

With the fixed seeds in the scripts, this produces 141 samples. The reported
mean absolute race gradient increases from approximately 0.1424 to 0.4478,
while its mean importance rank improves from 5.16 to 2.62 (rank 1 is most
important).
