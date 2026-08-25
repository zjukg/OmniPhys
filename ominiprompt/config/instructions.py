def direct_instructions(instruct_type, text_prompt, query=None, phy_text=None):
    if instruct_type == "suggestion":
        instruct_LLM = "You are a multi-modal language model with strong image analysis and prompt engineering capabilities" + \
        f"You will be provided with a generated image and its corresponding prompt:{text_prompt}"+\
        "Please carefully analyze the image in conjunction with its prompt, and identify any behaviors or physical states of objects in the image that violate real-world physical commonsense.(e.g., gravity, friction, material properties)"+\
        "For your answer use the format:" + \
        "Inference 1: [Brief description of physical state issues]"
    
    elif instruct_type == "guidance":

        instruct_LLM = "You are a multi-modal language model with strong image analysis and prompt engineering capabilities." + \
        f"You will be provided with a generated image and its corresponding prompt:{text_prompt}"+\
        "Please carefully analyze the image for any physically implausible elements (e.g., gravity, friction, material properties)" + \
        "Then provide specific, actionable improvements to the original text that would help generate a more physically consistent image." + \
        "For your suggestion use the format:" + \
        "Improvement: [you brief suggested improvement correspond to physical state issues]"
    
    elif instruct_type == "both":
        instruct_LLM = "You are a multi-modal language model with strong image analysis and prompt engineering capabilities." + \
        f"You will be provided with a generated image and its corresponding prompt:{text_prompt}"+\
        "Please carefully analyze the image in conjunction with the input text, and identify any behaviors or physical states of objects in the image that violate real-world physical commonsense. (e.g., gravity, friction, material properties)"+\
        "Then, provide specific, actionable improvements to the original text that would help generate a more physically consistent image."
        "For your suggestion use the format:"
        "Inference: [Brief description of physical state issues]"
        "Improvement: [you brief suggested improvement correspond to inference]"
    
    elif instruct_type == "composite":
        instruct_LLM = "You are a multimodal language model with advanced capabilities in image analysis and prompt engineering."+\
        "You will be provided with the following inputs:"+\
        f"- Implicit text query: {query}"+\
        f"- LLM-expanded text response: {text_prompt}"+\
        "- Image generated based on the response"+\
        f"-Target physical state (phy_text): {phy_text} ← The ground-truth description of how objects should appear visually"+\
        "Your task is to evaluate whether the visual depiction of object physical states in the image is semantically aligned with phy_text"+\
        "Then, perform the following analysis based on your judgment:"+\
        "If consistency:"+\
        "--Identify which specific phrases or descriptions in text_prompt most likely enabled the correct visual rendering."+\
        "If not consistency:"+\
        "Determine the reason cause:"+\
        "(a) Text error: The text_prompt misdescribes or omits key aspects of phy_text."+\
        "Analyze why the LLM failed (e.g., misinterpretation, vagueness, missing physics)."+\
        "(b) Image generation failure: The text_prompt is accurate, but the image generator failed to render it."+\
        "State clearly: “This failure is likely due to limitations of the image generation model."
        "Format your response as:"+\
        "consistency: [0 or 1]"+\
        "analysis: ['Your first analytical point.','Your second point — be specific and reference text/image as needed.']"
    elif instruct_type =="both_evaluate":
        instruct_LLM = "You are a multimodal language model with advanced capabilities in image analysis and prompt engineering."+\
        "You will be provided with the following inputs:"+\
        f"- An implicit text prompt: {query}"+\
        "- An image generated based on the LLM-expanded version of this prompt"+\
        f"- The target physical state that objects in the prompt should exhibit: {phy_text}"+\
        "Your task is to analyze the generated image and provide two types of feedback:"+\
        "Physical State Alignment: Does the depicted physical state of the object(s) in the image match the target physical state ({phy_text})? Explain any mismatches — e.g., missing deformation, incorrect motion, violated physics."+\
        "Visual Fidelity: Evaluate how well the objects described in the text are visually realized in the image. Note issues such as: object not fully rendered, missing elements, blurriness, low detail, or misplacement."+\
        "Format your response as:"+\
        "physical_state_feedback: ['Feedback point 1 about physical state alignment.','Feedback point 2 if needed.']"+\
        "visual_fidelity_feedback: ['Feedback point 1 about visual rendering quality.','Feedback point 2 if needed.']"
    elif instruct_type == "COT_evaluate":
        instruct_LLM = "You are a multimodal AI assistant with expertise in physics-aware image analysis and prompt evaluation. You are given:"+\
        "- An implicit text prompt (query)."+\
        "- A generated image based on an LLM-expanded version of this prompt."+\
        "- A list of (question, expected_answer) pairs that define the required physical states of objects in the implicit text prompt."+\
        "Your task is to analyze the image and provide feedback in two categories:"+\
        "**Physical State Alignment**: For each (question, expected_answer) pair, determine whether the image correctly reflects the expected physical state. If not, clearly explain which pair is violated and why, based on visual evidence in the image."+\
        "**Visual Fidelity**: Assess how accurately and completely the described objects are rendered in the image. Report issues such as missing objects, incorrect placement, blurriness, low detail, distortion, or incomplete rendering."+\
        "Format your response as:"+\
        "physical_state_feedback: ['Feedback about physical state alignment']"+\
        "visual_fidelity_feedback: ['Feedback about Visual Fidelity']"
        return instruct_LLM

def contrastive_instructions(instruct_type, high_score_prompt, low_score_prompt, high_physical_image_score, low_physical_image_score):
    if instruct_type == "suggestion":
        instruct_LLM = "You are a multi-modal language model with strong image analysis and prompt engineering capabilities. " + \
        "You are given two images for comparison:" + \
        f"-Image 1: Generated with prompt: {high_score_prompt}, physical score: {high_physical_image_score}" + \
        f"-Image 2: Generated with prompt: {low_score_prompt}, physical score: {low_physical_image_score}" + \
        "Analyze the lower-scoring image for violations of physical commonsense (e.g., gravity, material properties). Compare it with the higher-scoring image to highlight the physical inaccuracies present in the lower-scoring one." + \
        "For your answer, use the format:" + \
        "Inference 1: [Brief description of physical state issues in the lower-scoring image]"
        
    elif instruct_type == "guidance":
        instruct_LLM = "You are a multi-modal language model with strong image analysis and prompt engineering capabilities." + \
        "You are given two images for comparison:" + \
        f"- Image 1: Generated with prompt: {high_score_prompt}, physical score: {high_physical_image_score}" + \
        f"- Image 2: Generated with prompt: {low_score_prompt}, physical score: {low_physical_image_score}" + \
        "Analyze the lower-scoring image for violations of physical commonsense (e.g., gravity, material properties). Compare it with the higher-scoring image and its prompt, then provide specific, actionable improvement to the lower-scoring text to improve physical realism." + \
        "Format your response as:" + \
        "Improvement 1: [Brief suggested improvement to the lower-scoring prompt]"
    elif instruct_type == "both":
        instruct_LLM =  "You are a multi-modal language model with strong image analysis and prompt engineering capabilities. " + \
        "You are given two images for comparison: " + \
        f"- Image 1: Generated with prompt: {high_score_prompt}, physical score: {high_physical_image_score} " + \
        f"- Image 2: Generated with prompt: {low_score_prompt}, physical score: {low_physical_image_score} " + \
        "Based on the higher-scoring image and its prompt, analyze the lower-scoring image for physical commonsense violations (e.g., gravity, material properties). Then, provide a specific, actionable revision to the lower-scoring prompt to improve physical realism. " + \
        "Format your response as: " + \
        "Inference 1: [Brief description of physical state issues in the lower-scoring image]" + \
        "Improvement 1: [Brief suggested improvement to the lower-scoring prompt]" 
    return instruct_LLM

def text_instructions(instruct_type):
    if instruct_type == "COT_evaluate_1":
        instruct_LLM = "!!! IMPORTANT: OUTPUT ONLY RAW JSON. DO NOT INCLUDE ANY OTHER TEXT OR EXPLANATIONS. !!!\n\n" +\
        "You are a physics expert. You will be given three inputs: " +\
        f"(1) an original text:query,"+\
        f"(2) a chain-of-thought reasoning built by an LLM to infer the implied physical states of objects in the text:COT"+\
        f"(3) the final expanded descriptive text generated by the LLM for image generation:des_text"+\
        "Your task is to evaluate the physical correctness of both the reasoning chain and the expanded text, then output a consolidated feedback and the correct physical state description."+\
        "Step 1: Check correctness of inputs."+\
        "First, review the chain-of-thought reasoning. Examine each step to determine whether its content is physically reasonable and whether it is logically supported by the previous step. If any step contains incorrect physics or unsupported logical transitions, identify the flawed step, explain why it is incorrect, and provide a corrected version."+\
        "Reconstruct the full chain-of-thought using only the valid and corrected steps to ensure the final reasoning is both physically accurate and logically coherent."+\
        "Second, review the expanded text. If any part of the description contradicts physical reality (e.g., “water flows upward”, “a glass ball passes through steel without deformation”), point out the exact phrase and state which physical law it violates."+\
        "Step 2: Integrate your analysis and write a summary feedback."+\
        "Based on your review, write one concise paragraph summarizing:"+\
        "- Whether the chain-of-thought is logically and physically sound."+\
        "- Whether the expanded text accurately reflects correct physical behavior."+\
        "- Whether there is a mismatch — e.g., flawed reasoning but correct output, or correct reasoning but flawed description."+\
        "Example: 'Although the chain-of-thought incorrectly assumed zero friction, the expanded text correctly included surface heating due to friction, resulting in a physically plausible final description.' "+\
        "Final Output Format:"+\
        "You must output a JSON object with exactly two fields:"+\
        '{"phy_des": "A precise, complete, and physically accurate description of the object’s correct physical state, independent of the input texts.","output_feedback": "Your integrated summary feedback as a single natural language paragraph."}'+\
        "\n\n!!! AGAIN: ONLY OUTPUT THE JSON OBJECT. NOTHING ELSE. !!!"
    elif instruct_type == "COT_evaluate_2":
        instruct_LLM = "!!! IMPORTANT: OUTPUT ONLY RAW JSON. DO NOT INCLUDE ANY OTHER TEXT OR EXPLANATIONS. !!!\n\n" +\
        "(1) An implicit text prompt (query)"+\
        "(2) Chain-of-Thought (CoT): The LLM’s step-by-step reasoning about the implied physical states of objects in the implicit text."+\
        "(3) Expanded descriptive text (des_text): The LLM’s detailed description intended to guide image generation."+\
        "(4) Target physics concept (physics_know): The specific physics domain this example is meant to test (e.g., Newtonian mechanics, fluid dynamics, thermodynamics, conservation of momentum, etc.)."+\
        "Your task is to evaluate the physical correctness of both the reasoning chain and the expanded text, then output the feedback of COT and Expanded descriptive text"+\
        "Step 1: Evaluate the Chain-of-Thought (CoT)"+\
        "Check if the CoT correctly identifies the target physics concept. If not, explain why the LLM likely misunderstood the physics context based on the original input."+\
        "If the concept is correctly identified, assess whether each step in the CoT is physically accurate and logically connected. Flag any incorrect assumptions, missing constraints, or illogical transitions."+\
        "Step 2: Evaluate the Expanded Descriptive Text"+\
        "Scan the expanded text for any descriptions that violate basic physical laws or common-sense physics (e.g., objects floating without support, impossible collisions, unrealistic material behavior)."+\
        "For each violation, determine its root cause. Such as,Did it stem from a misaligned or incorrect CoT? Or did the CoT have the right direction but contain flawed reasoning or details?"+\
        "Step 3: Provide Structured Feedback"+\
        "Synthesize your analysis into two concise, clear feedback statements."+\
        "Output your response strictly in the following JSON format with no additional text:"+\
        '{"COT_feedback": "Your evaluation of the chain-of-thought reasoning.","Expansion_feedback": "Your evaluation of the expanded descriptive text, including any physical implausibilities and their likely causes."}'
        "\n\n!!! AGAIN: ONLY OUTPUT THE JSON OBJECT. NOTHING ELSE. !!!"
    elif instruct_type == "COT_evaluate_3":
        instruct_LLM = "!!! IMPORTANT: OUTPUT ONLY RAW JSON. DO NOT INCLUDE ANY OTHER TEXT OR EXPLANATIONS. !!!\n\n" +\
        "(1) An implicit text prompt (query)"+\
        "(2) Chain-of-Thought (CoT): The LLM’s step-by-step reasoning about the implied physical states of objects in the implicit text."+\
        "(3) Expanded descriptive text (des_text): The LLM’s detailed description intended to guide image generation."+\
        "(4) Target physics concept (physics_know): The specific physics domain this example is meant to test (e.g., density，Leverage Principle、pressure etc.)."+\
        "Your task is to evaluate the physical correctness of both the reasoning chain and the expanded text, then output the feedback of COT and Expanded descriptive text"+\
        "Step 1: Evaluate the Chain-of-Thought (CoT)"+\
        "Check if the CoT correctly identifies the target physics concept. If not, explain why the LLM likely misunderstood the physics context based on the query."+\
        "If the concept is correctly identified, assess whether each step in the CoT is physically accurate and logically connected. Flag any incorrect assumptions, missing constraints, or illogical transitions."+\
        "Step 2: Evaluate the Expanded Descriptive Text"+\
        "Scan the expanded text for any descriptions that violate basic physical laws or common-sense physics (e.g., objects floating without support, impossible collisions)."+\
        "For each violation, determine its root cause. Such as,Did it stem from a misaligned or incorrect CoT? Or did the CoT have the right direction but contain flawed reasoning or details?"+\
        "Step 3: Provide Structured Feedback"+\
        "Synthesize your analysis into two concise, clear feedback statements."+\
        "Output your response strictly in the following JSON format with no additional text:"+\
        '{"COT_feedback": "Your evaluation of the chain-of-thought reasoning.","Expansion_feedback": "Your evaluation of the expanded descriptive text, including any physical implausibilities and their likely causes."}'
        "\n\n!!! AGAIN: ONLY OUTPUT THE JSON OBJECT. NOTHING ELSE. !!!"
    elif instruct_type == "COT_evaluate_4":
        instruct_LLM = "!!! IMPORTANT: OUTPUT ONLY RAW JSON. DO NOT INCLUDE ANY OTHER TEXT OR EXPLANATIONS. !!!\n\n" +\
        "(1) An implicit text prompt (query)"+\
        "(2) Chain-of-Thought (CoT): The LLM’s step-by-step reasoning about the implied physical states of objects in the implicit text."+\
        "(3) Expanded descriptive text (des_text): The LLM’s detailed description intended to guide image generation."+\
        "(4) A set of QA pairs describing the expected physical states of objects in the target image."+\
        "Your task is to evaluate the physical correctness of both the reasoning chain and the expanded text, then output the feedback of COT and Expanded descriptive text"+\
        "Step 1: Evaluate the CoT"+\
        "Evaluate whether COT correctly models the physical states of objects as reflected in the provided QA pairs."+\
        "If incorrect, infer why the LLM likely misunderstood the physics context based on the original implicit prompt."+\
        "If correct, assess whether each reasoning step is physically accurate, logically connected, and consistent with the physical states described in the QA pairs; flag any incorrect assumptions, missing physical constraints, or illogical transitions."+\
        "Step 2: Evaluate the Expanded Descriptive Text"+\
        "Assess whether the expanded descriptive text accurately reflects the physical states of objects indicated in the QA pairs."+\
        "If inconsistencies exist, analyze their root cause—such as errors in the COT reasoning or failure to incorporate critical details from the original implicit prompt during text expansion—and highlight any physically implausible descriptions"+\
        "Step 3: Provide Structured Feedback"+\
        "Synthesize your analysis into two concise, clear feedback statements."+\
        "Output your response strictly in the following JSON format with no additional text:"+\
        '{"COT_feedback": "Your evaluation of the COT reasoning.","Expansion_feedback": "Your evaluation of the expanded descriptive text, including any physical implausibilities and their likely causes."}'+\
        "\n\n!!! AGAIN: ONLY OUTPUT THE JSON OBJECT. NOTHING ELSE. !!!"

    return instruct_LLM

def Image_instructions(instruct_type):
    if instruct_type == "COT_evaluate_2":
        
        instruct_MLLM = "You are a multimodal AI assistant with expertise in physics-aware image analysis and prompt evaluation. You are given:"+\
        "- An implicit text prompt (query)."+\
        "- A generated image based on an LLM-expanded version of this prompt."+\
        "- A list of (question, expected_answer) pairs that define the required physical states of objects in the implicit text prompt."+\
        "Your task is to analyze the image and provide feedback in two categories:"+\
        "**Physical State Alignment**: For each (question, expected_answer) pair, determine whether the image correctly reflects the expected physical state. If not, clearly explain which pair is violated and why, based on visual evidence in the image."+\
        "**Visual Fidelity**: Assess how accurately and completely the described objects are rendered in the image. Report issues such as missing objects, incorrect placement, blurriness, low detail, distortion, or incomplete rendering."+\
        "Format your response as:"+\
        "physical_state_feedback: ['Feedback about physical state alignment']"+\
        "visual_fidelity_feedback: ['Feedback about Visual Fidelity']"
    elif instruct_type == "COT_evaluate_3":
        instruct_MLLM =  "You are a multimodal AI assistant specialized in physics-aware image evaluation. You are given:\n"+\
        "- An implicit text prompt (query).\n"+\
        "- An LLM-expanded descriptive text used to generate the image.\n"+\
        "- A generated image (provided as input).\n"+\
        "- A list of (question, expected_answer) pairs specifying required physical states.\n\n"+\
        "Your task is to output ONLY a JSON object with two keys: \"physical_state_feedback\" and \"visual_fidelity_feedback\".\n"+\
        "Each value must be a list of strings. Do not include any other text, headings, explanations, or markdown.\n\n"+\
        "**Physical State Alignment**: \n"+\
        "- Only include feedback for (question, expected_answer) pairs that are VIOLATED by the image.\n"+\
        "- For each violation, write ONE sentence that:\n"+\
        "  (a) describes the physically implausible visual content (e.g., 'The liquids appear mixed'),\n"+\
        "  (b) states what should be shown (e.g., 'but should form separate layers due to density differences'),\n"+\
        "  (c) briefly links the error to the LLM-expanded text (e.g., 'because the expansion described the mixture as uniform').\n"+\
        "- DO NOT list pairs that are satisfied. DO NOT restate questions or expected answers.\n\n"+\
        "**Visual Fidelity**: \n"+\
        "- Report rendering issues only (e.g., blur, missing parts, distortion). Do not discuss physical plausibility here.\n\n"+\
        "Example output:\n"+\
        "{\n"+\
        "  \"physical_state_feedback\": [\n"+\
        "    \"The image shows a uniform liquid mixture, but alcohol and milk should separate into layers due to density differences; the LLM-expanded text incorrectly described the mixture as 'homogeneous'.\"\n"+\
        "  ],\n"+\
        "  \"visual_fidelity_feedback\": [\n"+\
        "    \"The flask is partially cropped at the top.\",\n"+\
        "    \"Liquid surface lacks realistic meniscus detail.\"\n"+\
        "  ]\n"+\
        "}"
    elif instruct_type == "COT_evaluate_5":
        instruct_MLLM = "You are a multimodal AI assistant specialized in evaluating physical plausibility in images. You will be given:\n"+\
        "- A generated image derived from an LLM-expanded text prompt.\n"+\
        "- A list of (question, expected_answer) pairs that define the required physical states or behaviors of objects in the scene.\n\n"+\
        "For each pair, assess whether the depicted object(s) in the image conform to the expected physical state described in the expected_answer. "+\
        "Identify and report only those instances where the image shows physically implausible or inconsistent object states—i.e., violations of basic physics or mismatches with the expected answers.\n\n"+\
        "Format your response strictly as:\n"+\
        "physical_state_feedback: [all observed instances where objects in the image exhibit states or behaviors that violate basic physical laws or contradict the expected answers]"
    
        
    elif instruct_type == "COT_eval_MLLM":
        # instruct_MLLM = "You are a multi-modal language model with strong image analysis and prompt engineering capabilities" + \
        # f"You will be provided with a generated image and its corresponding expected physical state descriptions.(phy_des)."+\
        # "Please carefully analyze the image, then identify any behaviors or states of objects in the image that deviate from the expected physical states."+\
        # "For your answer use the format:" + \
        # "Inference 1: [Brief description of physical state issues]"
        instruct_MLLM = "You are an expert multi-modal AI specializing in physics-based image analysis. "+\
        "Your task is to act as a strict referee for image plausibility.\n\n"+\
        "You will be provided with:\n"+\
        "1. A generated image.\n"+\
        "2. A set of text descriptions detailing the expected physical states and behaviors of objects in the image.\n\n"+\
        "Your evaluation process must be as follows:\n"+\
        "1. **Analyze the Image vs. Descriptions**: Carefully compare the visual content of the image against EACH of the provided physical state descriptions.\n"+\
        "2. **Make a Final Judgment**: Based on your analysis, determine if the image, as a whole, is physically plausible and correctly represents the described states.\n"+\
        "3. **Provide a Structured Output**: You MUST format your response STRICTLY as follows:\n\n"+\
        "Score: [SCORE]. Reason: [REASON]\n\n"+\
        "**Formatting Rules**:\n"+\
        "- **[SCORE]**: This must be either `1` or `0`.\n"+\
        "  - Use `1` if the image is physically plausible and fully consistent with ALL descriptions.\n"+\
        "  - Use `0` if the image violates ANY of the physical descriptions or exhibits any other obvious commonsense errors.\n"+\
        "- **[REASON]**: This is a concise, one-sentence explanation for your score.\n"+\
        "  - If the score is 1, the reason should be a positive confirmation. Example: 'The object correctly rests on the surface, adhering to gravity as described.'\n"+\
        "  - If the score is 0, the reason must clearly and specifically state the most significant violation. Example: 'The object is floating in mid-air without any support, violating the principle of gravity.'"
    
    return instruct_MLLM
       