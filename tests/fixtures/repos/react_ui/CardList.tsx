interface CardItem {
  id: string;
  title: string;
  imgUrl: string;
}

export const CardList = ({ items }: { items: CardItem[] }) => {
  return (
    <div>
      {items.map((item) => (
        <div onClick={() => console.log(item.id)}>
          <img src={item.imgUrl} />
          <span>{item.title}</span>
        </div>
      ))}
    </div>
  );
};
