import random

import nltk
from nltk.corpus import wordnet

from mutation.mutation_operator import MutationOperator, operator_registry
from utils.analysis_helpers import CATEGORICAL

nltk.download('wordnet', quiet=True)


@operator_registry.register
class ReplaceSynonyms(MutationOperator):
    """
    Synonym Replacement (Textual)
    Simulates natural linguistic variability by replacing some words of a
    textual feature with their WordNet synonyms.

    Parameters:
    - row_percentage: The percentage of rows to modify.
    - word_percentage: The percentage of words to replace in each selected row
      (at least one word).
    """

    name = 'replace_synonyms'
    column_types = (CATEGORICAL,)
    default_params = {'row_percentage': 10, 'word_percentage': 15}
    order = 40

    def _validate_params(self):
        self._check_percentage('row_percentage')
        self._check_percentage('word_percentage')

    def _mutate(self, df, column):
        rows_to_modify = self._select_rows(df, self.params['row_percentage'])

        for idx in rows_to_modify:
            if isinstance(df.at[idx, column], str):  # Skip missing values
                df.at[idx, column] = self._synonym_replacement(df.at[idx, column])

        return rows_to_modify

    def _synonym_replacement(self, text):
        """Replace some words of the text, chosen at random, with a random synonym."""
        words = text.split()
        num_words_to_replace = max(1, int(len(words) * (self.params['word_percentage'] / 100)))
        words_to_replace_indices = random.sample(range(len(words)), min(num_words_to_replace, len(words)))

        for idx in words_to_replace_indices:
            synonyms = self._find_synonyms(words[idx])
            if synonyms:
                words[idx] = random.choice(synonyms)

        return ' '.join(words)

    @staticmethod
    def _find_synonyms(word):
        """WordNet synonyms of a word, without duplicates."""
        synonyms = []
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym != word and synonym not in synonyms:
                    synonyms.append(synonym)
        return synonyms
