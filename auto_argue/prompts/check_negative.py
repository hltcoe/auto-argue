"""Prompt for checking if a sentence contains negative assertions."""

DEFAULT_SYSTEM_PROMPT = """You are an expert at identifying negative assertions in text.
Negative assertions are claims that state or imply that some piece of information is 
unknown or otherwise not supported by the corpus; they're not merely statements that 
have a negative valence to them.
Your task is to determine if a sentence contains any claims, findings, or results 
that are negative assertions.
Consider the following aspects when making your decision:
1. Direct negations (no, not, never)
2. Negative findings (failed to, unable to)
3. Contradictions or opposing results
4. Absence of effects or relationships
5. Limitations or shortcomings
6. Negative comparisons

Respond with ONLY 'YES' or 'NO' in English."""

DEFAULT_USER_PROMPT = """Does this sentence contain any negative assertions?

Examples:
1. Sentence: Both Richards and Umansky are said to have cheated while married, but at the time of this writing, the rumors remain unconfirmed.
Answer (YES/NO): YES

2. Sentence: Lady Gaga has had a substantial impact on the music industry.
Answer (YES/NO): NO

3. Sentence: There is still no definitive theory as to coronovirus disease's origins.
Answer (YES/NO): YES

4. Sentence: It is still unclear what motivated Kohberger to carry out the murders and why he chose the rental home near the University of Idaho campus.
Answer (YES/NO): YES

5. Sentence: The environmental study showed promising results for new irrigation techniques.
Answer (YES/NO): NO

6. Sentence: Luxury dog breeds are expected to increase in popularity over the next 10 years.
Answer (YES/NO): NO

7. Sentence: It remains unknown whether this new drug will help Sally's condition.
Answer (YES/NO): YES

8. Sentence: Still, not all bacteria are harmful; many play essential roles in digestion and immunity.
Answer (YES/NO): NO

Sentence: {sentence}
Answer (YES/NO):"""

NEGATIVE_ASSERTION_DEFAULT_RESPONSE = None
