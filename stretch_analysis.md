## Analysis
The custom EntityRuler significantly improved the detection of domain-specific climate entities such as "COP28", "IPCC AR6", and "2°C target", which were not consistently recognized by the base spaCy model. When placed before the NER component, the rule-based system correctly prioritized climate terminology and improved entity classification consistency.

However, when the EntityRuler was placed after the statistical NER, spaCy’s model often overwrote rule-based outputs (e.g., "Paris Agreement" being labeled as EVENT instead of AGREEMENT), demonstrating the dominance of the pretrained model in the pipeline order.

Overall, the custom rules improved recall for climate-specific entities without significantly harming precision, showing that hybrid NER systems benefit from careful pipeline ordering and highly specific patterns.