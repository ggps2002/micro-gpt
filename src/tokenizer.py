class CharTokenizer:
    def __init__(self, text):
        """
        Build vocabulary from the given text.

        """ 
        # Get unique characters and sort them
        chars = sorted(list(set(text)))

        #Character -> ID
        self.stoi = {
            ch: idx
            for idx, ch in enumerate(chars)
        }

        #ID -> Character
        self.itos = {
            idx: ch
            for ch, idx in self.stoi.items()
        }

        # Vocabulary size
        self.vocab_size = len(chars)

    def encode(self, text):
        """
        Convert text into token IDs.
        Example:
            "hi" -> [10, 20]

        """

        return [
            self.stoi[ch]
            for ch in text
        ]
    
    def decode(self, tokens):
        """
        Convert token IDs back into text.
        Example:
            [10, 20] -> "hi"
        """
        return "".join(
            self.itos[token]
            for token in tokens
        )