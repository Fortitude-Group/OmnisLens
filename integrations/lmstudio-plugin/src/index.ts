import { createConfigSchematics, type Generator, type PluginContext } from "@lmstudio/sdk";
import { DEFAULT_BASE_URL, generate } from "./generator.js";

const configSchematics = createConfigSchematics()
  .field(
    "baseUrl",
    "string",
    {
      displayName: "oil serve address",
      subtitle: "Where oil serve is listening. The visualiser is at the same address.",
      placeholder: DEFAULT_BASE_URL,
    },
    DEFAULT_BASE_URL,
  )
  .field(
    "model",
    "string",
    {
      displayName: "Model id",
      subtitle: "Leave empty to use the first model oil serve lists.",
    },
    "",
  )
  .field(
    "showVisualiserLink",
    "string",
    {
      displayName: "Show visualiser link (yes or no)",
      subtitle: "Adds a link to the glass-box visualiser after each reply.",
    },
    "yes",
  )
  .build();

const generator: Generator = async (ctl, history) => {
  const config = ctl.getPluginConfig(configSchematics);
  await generate(ctl, history, {
    baseUrl: config.get("baseUrl"),
    model: config.get("model"),
    showVisualiserLink: config.get("showVisualiserLink").trim().toLowerCase() !== "no",
  });
};

export async function main(context: PluginContext): Promise<void> {
  context.withConfigSchematics(configSchematics).withGenerator(generator);
}
