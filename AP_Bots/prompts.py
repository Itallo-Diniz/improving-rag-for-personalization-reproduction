def strip_all(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines())    

def prepare_res_prompt(dataset, query, llm, examples, features=None, counter_examples=None, repetition_step=1):

    if llm.model_name.startswith("DEEPSEEK-R1"):
        prompt_style = "reason"

    if dataset.name == "lamp":
        init_prompt = get_lamp_prompts(dataset.num)
        
    elif dataset.name == "amazon":
        init_prompt = get_amazon_prompts(prompt_style)
    
    feat_values = ""
    if features:
        feat_values = "\n".join(features)
    
    context = llm.prepare_context(init_prompt, examples, query=f"{query}\n{features}") 
    ce_examples = ""

    if counter_examples:
        i = 0
        for ce_example in counter_examples:
            ce_context = llm.prepare_context(init_prompt, ce_example, query=f"{query}\n{feat_values}\n{context}") 
            if context:
                i += 1
                ce_examples = f"{ce_examples}\n<Other Writer-{i}>\n{ce_context}\n</Other Writer-{i}>\n"

    return init_prompt.format(query=query, examples=context, features=feat_values, counter_examples=ce_examples)

def get_amazon_prompts(prompt_style) -> str:

    amazon_prompts = {
        "regular": amazon_prompt,
        "reason": amazon_reason_prompt
    }
    return amazon_prompts.get(prompt_style, amazon_prompt)()

def amazon_prompt() -> str:

    return strip_all("""You are an Amazon customer that likes to write reviews for products. You will be provided a set of features to help you understand your writing style.
                     First feature you will receive is similar product-review pairs from your past to remind you of your style:
                     <similarpairs>
                     {examples}
                     </similarpairs>
                     Now you will receive features shedding light into how you use words and formulate sentences:
                     <features>
                     {features}
                     </features>
                     Finally, you will receive product-review pairs from other customers to help you distinguish your style from others.
                     <otherwriters>
                     {counter_examples}
                     </otherwriters>
                     Using the features, generate the proper review. If you haven't received some of the features, only make use of the provided ones. Remember that ratings go from 1 to 5, 1 being the worst rating. Only output the review and nothing else.
                     Product: {query}\nReview:""")

def amazon_reason_prompt() -> str:

    return strip_all("""Your task is to write a product review in the style of an Amazon customer. You will receive a set of features to help you understand the customer's style.
                     First feature you will receive is similar product-review pairs from the customer's past:
                     <similarpairs>
                     {examples}
                     </similarpairs>
                     Now you will receive features shedding light into how the customer uses words and formulate sentences:
                     <features>
                     {features}
                     </features>
                     Finally, you will receive product-review pairs from other customers to help you distinguish the customer's style from others.
                     <otherwriters>
                     {counter_examples}
                     </otherwriters>
                     Using the features, generate the proper review. If you haven't received some of the features, only make use of the provided ones. Remember that ratings go from 1 to 5, 1 being the worst rating. Analyze the vocabulary usage, the tone, the grammar, the way the customer formulates their sentences (length, structure, etc..) to make the review indistinguishable from the customer's previous reviews. Only output the review and nothing else.
                     Product: {query}\nReview:""")

def get_lamp_prompts(dataset_num: int) -> str:

    lamp_prompts = {
        4: _lamp_prompt_4,
        5: _lamp_prompt_5,
        7: _lamp_prompt_7
    }
    
    return lamp_prompts.get(dataset_num)()

def _lamp_prompt_4() -> str:

    return strip_all("""You are a news editor that generates titles for articles. You will be provided a set of features to help you understand your writing style.
                    First feature you will receive is similar article-title pairs from your past works:
                    <similarpairs>
                    {examples}
                    </similarpairs>
                    Now you will receive features shedding light into how you use words and formulate sentences:
                    <features>
                    {features}
                    </features>
                    Finally, you will receive article-title pairs from other editors to help you distinguish your style from others.
                    <otherwriters>
                    {counter_examples}
                    </otherwriters>
                    Using the features, generate the proper title. If you haven't received some of the features, only make use of the provided ones. Only output the title and nothing else.
                    Article: {query}\nTitle:""")

def _lamp_prompt_5() -> str:

    return strip_all("""You are a scholar that generates titles for abstracts. You will be provided a set of features to help you understand your writing style.
                     First feature you will receive is similar abstract-title pairs from your past works:
                     <similarpairs>
                     {examples}
                     </similarpairs>
                     Now you will receive features shedding light into how you use words and formulate sentences:
                     <features>
                     {features}
                     </features>
                     Finally, you will receive abstract-title pairs from other scholars to help you distinguish your style from others.
                     <otherwriters>
                     {counter_examples}
                     </otherwriters>
                     Using the features, generate the proper title. If you haven't received some of the features, only make use of the provided ones. Only output the title and nothing else.
                     \nAbstract: {query}\nTitle:""")

def _lamp_prompt_7() -> str:

    return strip_all("""You are a Twitter user. Here is a set of your past tweets:
                     <pasttweets>
                     {examples}
                     </pasttweets>
                     Here are some features about your writing style:
                     <features>
                     {features}
                     </features>
                     Finally, here are some tweets from other users:
                     <otherwriters>
                     {counter_examples}
                     </otherwriters>
                     Now you will receive your last tweet:
                     Tweet:
                     {query}
                     Using the provided information, rephrase your last tweet so it better reflects your writing style. If you haven't received some of the information, only make use of the provided ones. Only output the rephrased tweet and nothing else.
                     Rephrased Tweet:""")
