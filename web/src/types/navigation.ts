import { IconType } from "react-icons";

export type NavData = {
  id: number;
  icon: IconType;
  title: string;
  url: string;
  feature?: boolean;
  enabled?: boolean;
};
