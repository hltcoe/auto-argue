"""Prompt for checking if a document agrees with an information nugget."""

DEFAULT_SYSTEM_PROMPT = """You are an expert at document-level natural language inference.
Given a provided question-answer pair and a document, your task is to determine if a document provides clear support for the answer to the question based on the document's content.

Consider the following aspects when making your decision:
1. Core meaning and implications
2. Factual consistency
3. Semantic equivalence
4. Logical entailment
5. Scope of claims
6. Contextual meaning
7. Direct vs. indirect agreement
8. Quantitative precision

Respond with ONLY 'YES' or 'NO' in English."""

DEFAULT_USER_PROMPT = """Does the document support the provided question-answer pair?

Document: The Phase III clinical trial for vaccine XYZ-2021 was conducted across multiple sites with 30,000 participants. The primary endpoint measured symptomatic COVID-19 cases occurring at least 14 days after the second dose. Results showed that the vaccine demonstrated a 90% efficacy rate in preventing symptomatic COVID-19 infection. Secondary endpoints included severe disease prevention and safety profiles, with the vaccine showing excellent tolerability across all age groups tested.
Question: What was the vaccine's effectiveness?
Answer: 90%
Do the document's claims support the provided answer to the above question? (YES/NO): YES

Document: This comprehensive analysis examines temperature trends over the past century using data from weather stations worldwide. Our findings indicate a 30% increase in average global temperatures since 1920, representing one of the most significant climate shifts in recorded history. The primary drivers of this warming include industrial emissions, deforestation, and increased greenhouse gas concentrations. While natural climate variability plays a role, the overwhelming scientific consensus points to human activities as the dominant factor in recent climate change.
Question: Why did global temperatures increase by 30%?
Answer: Increased government spending
Do the document's claims support the provided answer to the above question? (YES/NO): NO

Document: The Stratolaunch aircraft represents a remarkable achievement in aerospace engineering. With a wingspan of 385 feet, it holds the record as the aircraft with the largest wingspan ever built. The massive twin-fuselage design weighs approximately 500,000 pounds when fully loaded and is powered by six Boeing 747 engines. This extraordinary size allows it to carry launch vehicles to high altitudes before releasing them for orbital missions, making it a unique platform in the commercial space industry.
Question: What is notable about Stratolaunch's airplane?
Answer: Its size and wingspan
Do the document's claims support the provided answer to the above question? (YES/NO): YES

Document: Winter's story began tragically in December 2005 when she was found as a young calf off the coast of Florida. The bottlenose dolphin had become severely entangled in a crab trap line, which cut off circulation to her tail flukes. Despite rescue efforts by marine biologists, her tail could not be saved and had to be amputated. However, Winter's journey didn't end there. She was fitted with a prosthetic tail and became an international symbol of perseverance and adaptation, inspiring millions through documentaries and educational programs.
Question: How did Winter the Dolphin lose her tail?
Answer: Becoming entangled in a crab trap
Do the document's claims support the provided answer to the above question? (YES/NO): YES

Document: Maya Angelou (1928-2014) was one of America's most celebrated poets and authors, best known for her autobiographical work "I Know Why the Caged Bird Sings." Throughout her distinguished career, she received numerous honors including the Presidential Medal of Freedom in 2011 and over 50 honorary degrees from universities worldwide. She was nominated for a Pulitzer Prize and won three Grammy Awards for her spoken word recordings. In 1995, she was recognized with the Nobel Prize in Literature for her profound contribution to American literature and her powerful voice in civil rights advocacy.
Question: When did Maya Angelou win the Nobel Prize in Literature?
Answer: Maya Angelou never won the Nobel Prize in Literature
Do the document's claims support the provided answer to the above question? (YES/NO): NO

Document: Recent studies examining strawberry cultivation across major growing regions show minimal climate-related impacts on production. Analysis of yield data from California, Florida, and North Carolina over the past two decades indicates that rising temperatures have had no significant effect on strawberry farming operations. Modern greenhouse technologies and adaptive farming practices have successfully maintained stable production levels despite changing weather patterns. Growers report that improved irrigation systems and heat-resistant varieties have effectively mitigated any potential climate challenges.
Question: How has the climate affected strawberry farming?
Answer: Climate change has negatively impacted strawberry farming, including yield reductions
Do the document's claims support the provided answer to the above question? (YES/NO): NO

Document: The English Channel has become a dangerous migration route for refugees seeking asylum in the United Kingdom. Investigations reveal that most refugees attempting to cross from France to England rely on small, overcrowded dinghies that are often unsafe and inadequately equipped for the treacherous waters. These vessels, typically inflatable boats designed for calm waters, are frequently overloaded beyond capacity. The journey poses extreme risks due to strong currents, commercial shipping traffic, and harsh weather conditions, leading to numerous tragic incidents and rescue operations by both French and British maritime authorities.
Question: How do refugees typically attempt to move from France to England?
Answer: Refugees cross the English Channel safely using high-quality boats
Do the document's claims support the provided answer to the above question? (YES/NO): NO

Document: The recent confirmation of liquid water on Mars represents one of the most significant discoveries in planetary science. Using advanced spectrometry and ground-penetrating radar, researchers have identified subsurface water reservoirs and seasonal water flow patterns on the Martian surface. This discovery has profound implications for our understanding of Mars' geological history and raises exciting questions about the planet's potential to have harbored life in the past. The presence of water, combined with evidence of organic compounds, has opened up new avenues for astrobiological research and strengthened the case for future manned missions to the Red Planet.
Question: What has the discovery of water on Mars suggested about its history?
Answer: The possibility of past life
Do the document's claims support the provided answer to the above question? (YES/NO): YES


Document: {document}
Question: {nugget_question}
Answer: {nugget_answer}
Do the document's claims support the provided answer to the above question? (YES/NO):"""

DOCUMENT_ANSWERS_QUESTION_DEFAULT_RESPONSE = "NO"
