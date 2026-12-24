import os
from google import genai
import gradio as gr
from google.genai import types
from dotenv import load_dotenv


load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)


tones = {
    "Formal": "Rewrite the sentence in a formal tone.",
    "Casual": "Rewrite the sentence in a casual tone."
}


def tone_translator(sentence, tone):

    system_prompt = tones[tone]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.3,
            max_output_tokens=2000
        ),
        contents=sentence
    )

    return response.text


demo = gr.Interface(
    fn=tone_translator,

    inputs=[
        gr.Textbox(
            lines=3,
            placeholder="Enter a sentence to rewrite...",
            label="Input Text"
        ),

        gr.Radio(
            choices=list(tones.keys()),
            value="Formal",
            label="Tone"
        )
    ],

    outputs=gr.Textbox(
        lines=5,
        label="Rewritten Text"
    ),

    title="Interactive Tone Translator",

    description="Rewrite sentences in different tones using Gemini AI."
)


demo.launch(server_name="0.0.0.0", root_path="/gradio")