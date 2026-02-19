import os
import logging

import streamlit as st
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool




os.environ["CREWAI_TELEMETRY"] = "false"
logging.getLogger("crewai").setLevel(logging.ERROR)

load_dotenv()




st.set_page_config(
    page_title="AI News Generator ",
    page_icon="🤖",
    layout="wide"
)

st.title("📰 AI News Generator ")




with st.sidebar:

    st.header("Content Settings")

    topic = st.text_area(
        "Enter Topic",
        height=150,
        placeholder="Enter the topic you want to research..."
    )

    temperature = st.slider(
        "Temperature",
        0.0, 1.0, 0.7, 0.05
    )

    model_name = st.selectbox(
        "Ollama Model",
        [
            "llama3",
            "mistral",
            "phi3",
            "gemma"
        ]
    )

    generate_button = st.button(
        "Generate Content",
        use_container_width=True
    )




def generate_content(topic: str, temperature: float, model: str):

    

    llm = LLM(
        model=f"ollama/{model}",
        temperature=temperature,
        base_url="http://localhost:11434"
    )

    
    search_tool = SerperDevTool(n_results=10)

   

    researcher = Agent(
        role="Senior Research Analyst",

        goal=f"Research and analyze {topic} using reliable sources",

        backstory=(
            "You are an expert researcher skilled in web search, "
            "fact checking, and summarizing reliable sources."
        ),

        verbose=True,
        allow_delegation=False,

        tools=[search_tool],
        llm=llm
    )

    

    writer = Agent(
        role="Content Writer",

        goal="Write engaging, accurate blog posts from research",

        backstory=(
            "You turn complex research into clear, engaging articles."
        ),

        verbose=True,
        allow_delegation=False,

        llm=llm
    )

    

    research_task = Task(
        description=f"""
        Research this topic:

        {topic}

        Include:
        - Latest developments
        - Trends
        - Expert opinions
        - Statistics
        - Sources
        """,

        expected_output="""
        A structured report with:
        - Summary
        - Key Findings
        - Sources
        - Citations
        """,

        agent=researcher
    )

   

    writing_task = Task(
        description="""
        Write a professional blog post based on the research.

        Requirements:
        - Clear headings
        - Introduction
        - Conclusion
        - Inline citations
        - References
        - Markdown format
        """,

        expected_output="""
        A markdown blog post with:
        - H1 title
        - Subheadings
        - References
        - Good formatting
        """,

        agent=writer
    )

    

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        verbose=True
    )

    

    result = crew.kickoff(
        inputs={
            "topic": topic
        }
    )

    return result




if generate_button:

    if not topic.strip():

        st.warning("⚠️ Please enter a topic first.")

    else:

        with st.spinner("🔍 Researching and generating content..."):

            try:

                result = generate_content(
                    topic,
                    temperature,
                    model_name
                )

               

                st.subheader("📄 Generated Article")

                st.markdown(result.raw)

                

                st.download_button(
                    label="⬇️ Download Blog Post",
                    data=result.raw,
                    file_name=f"{topic.replace(' ', '_')}_article.md",
                    mime="text/markdown"
                )

            except Exception as e:

                st.error(f"❌ Generation failed: {e}")
