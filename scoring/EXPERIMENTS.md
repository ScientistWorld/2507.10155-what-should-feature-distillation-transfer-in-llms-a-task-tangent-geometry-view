# Experiments

## imdb_bert_classification

Can a compact language-model classifier, trained with help from a much larger classifier fine-tuned on the same task, classify the sentiment of unseen movie reviews more accurately, without growing beyond a fixed small size?

- **Measurement.** The submitted compact model makes binary sentiment predictions on the 25,000 official IMDB test reviews; these are other movies than the training reviews and the method never sees them. The evaluator runs the model itself. The score is accuracy (and macro-F1, which catches predictions skewed toward one class), averaged over three independently seeded training runs so that a single lucky seed does not decide the result.
- **Constraint.** The compactness requirement is a hard gate rather than a scored trade-off: a model wider, deeper or larger than the given compact student scores zero. So does a submission that cannot be loaded or that fails in any other way.
- **Reference points.** The large model itself reaches about 93-94%. A compact model trained only on the labels reaches about 89-90%. Better use of the large model shows up in the space between.
