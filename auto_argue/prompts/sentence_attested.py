"""Prompt for checking if a sentence is attested in (supported by) a document."""

DEFAULT_SYSTEM_PROMPT = """You are an expert at determining if statements are supported by a document.
Your task is to determine if a sentence's claims are supported by a provided document.
A sentence is supported by a document if and only if is entailed by the document.
Respond with ONLY 'YES' or 'NO' in English."""

DEFAULT_USER_PROMPT = """Is the following sentence supported by the provided document?

Examples:
1. Sentence: Deep learning models have achieved 98% accuracy on the ImageNet dataset.
Document: Deep learning models have revolutionized computer vision tasks, consistently outperforming traditional methods on large-scale image classification benchmarks. Notably, state-of-the-art architectures such as convolutional neural networks (CNNs) and transformer-based models have pushed accuracy levels to 98% on the ImageNet dataset. This achievement highlights the effectiveness of deep learning in recognizing complex patterns and fine-grained details within vast image collections. 
Answer (YES/NO): YES

2. Sentence: The sky appears blue due to Rayleigh scattering.
Document: The sky exhibits different colors depending on the time of day and atmospheric conditions. During sunrise and sunset, it often takes on shades of red and orange as light passes through a thicker layer of the atmosphere. Various factors, including air particles and pollutants, can influence these color variations.
Answer (YES/NO): NO

3. Sentence: Recent studies have shown a 15% increase in global temperatures.
Document: Recent studies have revealed significant changes in global climate patterns, including a 15% increase in global temperatures. Scientists attribute this rise to factors such as greenhouse gas emissions and deforestation. These temperature shifts have widespread consequences, affecting ecosystems, weather patterns, and sea levels.
Answer (YES/NO): YES

4. Sentence: Water boils at 100 degrees Celsius at sea level.
Document: The boiling point of a liquid depends on factors such as atmospheric pressure and altitude. In high-altitude regions, liquids can reach their boiling point at lower temperatures due to reduced air pressure. Different substances have varying boiling points based on their chemical properties and external conditions.
Answer (YES/NO): NO

5. Sentence: The new treatment method reduced recovery time by 40%.
Document: A recent medical study demonstrated that the Accelerated Healing Therapy (AHT) significantly improved patient outcomes, leading to a 40% reduction in recovery time. Researchers found that patients receiving AHT healed faster compared to those undergoing traditional methods. These findings suggest that AHT could enhance efficiency in medical care and improve overall patient well-being.
Answer (YES/NO): YES

6. Sentence: Researchers have identified three key factors affecting climate change.
Document: Researchers have identified three key factors affecting climate change: greenhouse gas emissions, deforestation, and industrial activities. These elements contribute to rising global temperatures, extreme weather patterns, and environmental imbalances. Addressing these factors is crucial for developing effective strategies to mitigate climate change and protect the planet.
Answer (YES/NO): YES

7. Sentence: The algorithm outperforms all existing methods on benchmark datasets.
Document: The newly developed NexusNet algorithm outperforms all existing methods on benchmark datasets, demonstrating superior accuracy and efficiency. Comparative testing shows that NexusNet achieves higher precision while maintaining faster processing times. These results highlight its potential for widespread application in data analysis and machine learning tasks.
Answer (YES/NO): YES

8. Sentence: The experiment was conducted in a controlled laboratory environment.
Document: The study was carried out in a natural setting, allowing researchers to observe real-world conditions. Participants were exposed to everyday variables, providing a more authentic representation of how the subject interacts in typical environments. This approach aimed to enhance the relevance and applicability of the findings.
Answer (YES/NO): NO

Sentence: {sentence}
Document: {document}
Answer (YES/NO):"""

SENTENCE_ATTESTED_DEFAULT_RESPONSE = "NO"
