import gradio as gr
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from youtube_transcript_api import YouTubeTranscriptApi
from dotenv import load_dotenv
import os
import re

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

prompt = ChatPromptTemplate.from_template("""
You are an expert content summarizer. Summarize the following YouTube video transcript.

Structure your summary as:
1. **Main Topic** - What is this video about?
2. **Key Points** - 5 most important points
3. **Takeaways** - What should the viewer remember?

Transcript:
{transcript}
""")

chain = prompt | llm | StrOutputParser()

def get_video_id(url):
    patterns = [
        r'v=([a-zA-Z0-9_-]{11})',
        r'youtu\.be/([a-zA-Z0-9_-]{11})',
        r'embed/([a-zA-Z0-9_-]{11})'
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def summarize(url):
    if not url:
        return "Please enter a YouTube URL."
    
    video_id = get_video_id(url)
    if not video_id:
        return "Invalid YouTube URL. Please check and try again."
    
    try:
        
        ytt = YouTubeTranscriptApi()
        transcript_list = ytt.fetch(video_id)
        transcript = " ".join([t.text for t in transcript_list])
        
        if len(transcript) > 12000:
            transcript = transcript[:12000]
        
        summary = chain.invoke({"transcript": transcript})
        return summary
    
    except Exception as e:
        return f"Error: {str(e)}\nMake sure the video has subtitles/captions enabled."

with gr.Blocks(title="YouTube Summarizer") as app:
    gr.Markdown("# YouTube Video Summarizer")
    gr.Markdown("Paste a YouTube URL and get an AI-powered summary instantly.")
    
    with gr.Row():
        url_input = gr.Textbox(
            label="YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            scale=4
        )
        submit_btn = gr.Button("Summarize", variant="primary", scale=1)
    
    output = gr.Markdown(label="Summary")
    
    submit_btn.click(fn=summarize, inputs=[url_input], outputs=[output])
    url_input.submit(fn=summarize, inputs=[url_input], outputs=[output])

app.launch()