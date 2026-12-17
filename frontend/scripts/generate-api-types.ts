// Regenerate with `bun run api:types` after exporting the backend's OpenAPI schema.
import { fileURLToPath } from "node:url";

type Schema = {
  $ref?: string;
  type?: string;
  enum?: unknown[];
  const?: unknown;
  anyOf?: Schema[];
  items?: Schema;
  properties?: Record<string, Schema>;
  required?: string[];
  additionalProperties?: boolean | Schema;
};

const identifier = (value: string) => value.replace(/[^\w]/g, "_");

function typeOf(schema: Schema): string {
  if (schema.$ref) return identifier(schema.$ref.split("/").at(-1)!);
  if (schema.enum) return schema.enum.map((value) => JSON.stringify(value)).join(" | ");
  if (schema.const !== undefined) return JSON.stringify(schema.const);
  if (schema.anyOf) return schema.anyOf.map(typeOf).join(" | ");
  switch (schema.type) {
    case "string":
      return "string";
    case "number":
    case "integer":
      return "number";
    case "boolean":
      return "boolean";
    case "null":
      return "null";
    case "array":
      return `Array<${typeOf(schema.items ?? {})}>`;
    case "object": {
      if (schema.properties) {
        return `{\n${Object.entries(schema.properties)
          .map(
            ([name, field]) =>
              `  ${JSON.stringify(name)}${schema.required?.includes(name) ? "" : "?"}: ${typeOf(field)};`,
          )
          .join("\n")}\n}`;
      }
      return `Record<string, ${typeof schema.additionalProperties === "object" ? typeOf(schema.additionalProperties) : "unknown"}>`;
    }
    default:
      return "unknown";
  }
}

const source = new URL("../../docs/backend/openapi.json", import.meta.url);
const contract: { components: { schemas: Record<string, Schema> } } = await Bun.file(
  fileURLToPath(source),
).json();
const definitions = Object.entries(contract.components.schemas).map(([name, schema]) => {
  // Responses include defaults even where OpenAPI does not mark fields required.
  return `export type ${identifier(name)} = ${typeOf({ ...schema, required: Object.keys(schema.properties ?? {}) })};`;
});
const output = new URL("../src/lib/api-types.ts", import.meta.url);
await Bun.write(
  fileURLToPath(output),
  `// Generated from docs/backend/openapi.json. Do not edit by hand.\n\n${definitions.join("\n\n")}\n`,
);
console.log("Generated src/lib/api-types.ts");
